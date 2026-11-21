import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase

import config

SPLITS = ("train", "val", "test")
SMILES_COLUMN = "Drug"
LABEL_COLUMN = "Y"
ID_COLUMN = "Drug_ID"
DEFAULT_OUTPUT_DIR = config.RESULTS_DIR / "analysis" / "dataset_audit"

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "HIV": {
        "source_file": "hiv.tab",
        "positive_label": 1,
        "negative_label": 0,
        "positive_label_meaning": (
            "Ativo no ensaio de atividade contra HIV; o conjunto HIV do TDC "
            "é descrito como predição da atividade de compostos contra o vírus."
        ),
        "interpretation_note": (
            "Atividade experimental de triagem não implica eficácia clínica."
        ),
        "references": [
            "https://tdcommons.ai/single_pred_tasks/hts/",
            "https://wiki.nci.nih.gov/display/NCIDTPdata/AIDS+Antiviral+Screen+Data",
            "https://doi.org/10.1039/C7SC02664A",
        ],
    },
    "SARSCoV2_InVitro": {
        "source_file": "sarscov2_vitro_touret.tab",
        "positive_label": 1,
        "negative_label": 0,
        "positive_label_meaning": (
            "Ativo contra SARS-CoV-2 no ensaio in vitro de triagem celular "
            "descrito pelo TDC para o conjunto de Touret et al."
        ),
        "interpretation_note": (
            "Atividade observada in vitro não implica eficácia clínica."
        ),
        "references": [
            "https://tdcommons.ai/single_pred_tasks/hts/",
            "https://doi.org/10.1038/s41598-020-70143-6",
        ],
    },
}

SUMMARY_FIELDS = [
    "dataset",
    "scope",
    "split",
    "records",
    "class_0_count",
    "class_1_count",
    "class_0_fraction",
    "class_1_fraction",
    "missing_smiles_count",
    "invalid_smiles_count",
    "valid_smiles_count",
    "missing_label_count",
    "invalid_label_count",
    "processable_binary_count",
    "exact_duplicate_rows",
    "duplicate_id_rows",
    "duplicate_raw_smiles_rows",
    "duplicate_canonical_molecule_rows",
    "unique_canonical_molecules",
    "classical_molecule_count",
    "classical_feature_count",
    "classical_class_0_count",
    "classical_class_1_count",
    "classical_labels_match_raw",
    "graph_molecule_count",
    "graph_class_0_count",
    "graph_class_1_count",
    "graph_labels_match_raw",
    "effective_count_both_formats",
    "input_file",
    "input_sha256",
]

ISSUE_FIELDS = [
    "dataset",
    "scope",
    "split",
    "record_index",
    "record_id",
    "issue",
    "duplicate_of_record_index",
    "smiles",
    "label",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(config.BASE_DIR.resolve()))


def _package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def _class_counts(labels: Any) -> dict[str, int]:
    values = np.asarray(labels).reshape(-1)
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    return {
        "0": int((numeric == 0).sum()),
        "1": int((numeric == 1).sum()),
        "other": int((~numeric.isin([0, 1]) & numeric.notna()).sum()),
        "missing": int(numeric.isna().sum()),
    }


def _analyze_records(
    dataset_name: str,
    scope: str,
    split_name: str,
    frame: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str | None], np.ndarray]:
    for column in (SMILES_COLUMN, LABEL_COLUMN):
        if column not in frame.columns:
            raise ValueError(
                f"{dataset_name}/{split_name}: coluna obrigatória '{column}' ausente."
            )

    frame = frame.reset_index(drop=True)
    smiles_values = frame[SMILES_COLUMN]
    labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    smiles_missing = smiles_values.isna() | smiles_values.astype("string").str.strip().eq("")
    canonical_smiles: list[str | None] = []
    smiles_invalid = np.zeros(len(frame), dtype=bool)

    for row_index, smiles_value in enumerate(smiles_values):
        if smiles_missing.iloc[row_index]:
            canonical_smiles.append(None)
            continue
        smiles = str(smiles_value)
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            canonical_smiles.append(None)
            smiles_invalid[row_index] = True
        else:
            canonical_smiles.append(
                Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            )

    label_missing = frame[LABEL_COLUMN].isna().to_numpy()
    label_invalid = (
        ~labels.isin([0, 1]).to_numpy() & ~labels.isna().to_numpy()
    )
    label_valid = labels.isin([0, 1]).to_numpy()
    smiles_valid = np.array([value is not None for value in canonical_smiles])
    processable = smiles_valid & label_valid

    duplicate_exact = frame.duplicated(keep="first").to_numpy()
    duplicate_ids = np.zeros(len(frame), dtype=bool)
    duplicate_raw_smiles = np.zeros(len(frame), dtype=bool)
    duplicate_canonical = np.zeros(len(frame), dtype=bool)
    duplicate_refs: dict[tuple[str, int], int] = {}

    if ID_COLUMN in frame.columns:
        ids = frame[ID_COLUMN]
        duplicate_ids = ids.notna().to_numpy() & ids.duplicated(keep="first").to_numpy()
        for index in np.flatnonzero(duplicate_ids):
            first = int(
                np.flatnonzero(ids.iloc[:index].eq(ids.iloc[index]).to_numpy())[0]
            )
            duplicate_refs[("duplicate_id", index)] = int(first)

    raw_smiles_keys = smiles_values.astype("string").str.strip()
    duplicate_raw_smiles = (
        raw_smiles_keys.notna().to_numpy()
        & raw_smiles_keys.ne("").to_numpy()
        & raw_smiles_keys.duplicated(keep="first").to_numpy()
    )
    for index in np.flatnonzero(duplicate_raw_smiles):
        first = int(np.flatnonzero(raw_smiles_keys.iloc[:index].eq(raw_smiles_keys.iloc[index]))[0])
        duplicate_refs[("duplicate_raw_smiles", index)] = first

    first_canonical_index: dict[str, int] = {}
    for index, canonical in enumerate(canonical_smiles):
        if canonical is None:
            continue
        if canonical in first_canonical_index:
            duplicate_canonical[index] = True
            duplicate_refs[("duplicate_canonical_molecule", index)] = (
                first_canonical_index[canonical]
            )
        else:
            first_canonical_index[canonical] = index

    exact_first_index: dict[tuple[str, ...], int] = {}
    row_keys = frame.astype("string").fillna("<NA>").apply(tuple, axis=1)
    for index, duplicate in enumerate(duplicate_exact):
        key = row_keys.iloc[index]
        if not duplicate:
            exact_first_index[key] = index
        else:
            duplicate_refs[("duplicate_exact_row", index)] = exact_first_index[key]

    issues: list[dict[str, Any]] = []

    def add_issue(index: int, issue: str, duplicate_of: int | None = None) -> None:
        record_id = (
            frame.at[index, ID_COLUMN]
            if ID_COLUMN in frame.columns and pd.notna(frame.at[index, ID_COLUMN])
            else ""
        )
        issues.append(
            {
                "dataset": dataset_name,
                "scope": scope,
                "split": split_name,
                "record_index": index + 1,
                "record_id": record_id,
                "issue": issue,
                "duplicate_of_record_index": (
                    duplicate_of + 1 if duplicate_of is not None else ""
                ),
                "smiles": (
                    "" if pd.isna(smiles_values.iloc[index]) else smiles_values.iloc[index]
                ),
                "label": (
                    "" if pd.isna(frame[LABEL_COLUMN].iloc[index]) else frame[LABEL_COLUMN].iloc[index]
                ),
            }
        )

    for index in range(len(frame)):
        if smiles_missing.iloc[index]:
            add_issue(index, "missing_smiles")
        elif smiles_invalid[index]:
            add_issue(index, "invalid_smiles")
        if label_missing[index]:
            add_issue(index, "missing_label")
        elif label_invalid[index]:
            add_issue(index, "invalid_label")
        for issue_name, mask in (
            ("duplicate_exact_row", duplicate_exact),
            ("duplicate_id", duplicate_ids),
            ("duplicate_raw_smiles", duplicate_raw_smiles),
            ("duplicate_canonical_molecule", duplicate_canonical),
        ):
            if mask[index]:
                add_issue(index, issue_name, duplicate_refs.get((issue_name, index)))

    summary = {
        "dataset": dataset_name,
        "scope": scope,
        "split": split_name,
        "records": int(len(frame)),
        "class_0_count": int((labels == 0).sum()),
        "class_1_count": int((labels == 1).sum()),
        "class_0_fraction": (
            float((labels == 0).sum() / len(frame)) if len(frame) else 0.0
        ),
        "class_1_fraction": (
            float((labels == 1).sum() / len(frame)) if len(frame) else 0.0
        ),
        "missing_smiles_count": int(smiles_missing.sum()),
        "invalid_smiles_count": int(smiles_invalid.sum()),
        "valid_smiles_count": int(smiles_valid.sum()),
        "missing_label_count": int(label_missing.sum()),
        "invalid_label_count": int(label_invalid.sum()),
        "processable_binary_count": int(processable.sum()),
        "exact_duplicate_rows": int(duplicate_exact.sum()),
        "duplicate_id_rows": int(duplicate_ids.sum()),
        "duplicate_raw_smiles_rows": int(duplicate_raw_smiles.sum()),
        "duplicate_canonical_molecule_rows": int(duplicate_canonical.sum()),
        "unique_canonical_molecules": int(len(first_canonical_index)),
    }
    return summary, issues, canonical_smiles, labels.to_numpy(dtype=float)


def _load_classical_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing"}
    with np.load(path, allow_pickle=False) as artifact:
        if "X" not in artifact or "y" not in artifact:
            raise ValueError(f"O arquivo clássico {path} deve conter X e y.")
        features = artifact["X"]
        labels = artifact["y"].reshape(-1)
    if features.ndim != 2:
        raise ValueError(f"As características em {path} devem ser uma matriz 2D.")
    return {
        "status": "present",
        "molecule_count": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "feature_dtype": str(features.dtype),
        "label_count": int(labels.size),
        "labels": labels.astype(float).tolist(),
        "class_counts": _class_counts(labels),
        "x_y_count_match": bool(features.shape[0] == labels.size),
        "path": _relative_path(path),
        "sha256": _sha256(path),
    }


def _load_graph_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing"}
    graph_dicts = torch.load(path, map_location="cpu", weights_only=True)
    graph_labels: list[float] = []
    for graph_index, graph in enumerate(graph_dicts):
        if "y" not in graph:
            raise ValueError(f"Grafo {graph_index} em {path} não possui rótulo y.")
        graph_labels.extend(
            torch.as_tensor(graph["y"]).reshape(-1).to(torch.float64).tolist()
        )
    return {
        "status": "present",
        "molecule_count": int(len(graph_dicts)),
        "label_count": int(len(graph_labels)),
        "labels": graph_labels,
        "class_counts": _class_counts(graph_labels),
        "graph_y_count_match": bool(len(graph_dicts) == len(graph_labels)),
        "path": _relative_path(path),
        "sha256": _sha256(path),
    }


def _labels_match(actual: list[float], expected: list[float]) -> bool:
    return len(actual) == len(expected) and bool(
        np.array_equal(
            np.asarray(actual, dtype=float),
            np.asarray(expected, dtype=float),
            equal_nan=True,
        )
    )


def _records_by_canonical(
    canonical_by_split: dict[str, list[str | None]],
    labels_by_split: dict[str, np.ndarray],
) -> dict[str, list[tuple[str, int, float]]]:
    records: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    for split_name, canonical_smiles in canonical_by_split.items():
        labels = labels_by_split[split_name]
        for index, canonical in enumerate(canonical_smiles):
            if canonical is not None:
                records[canonical].append((split_name, index, float(labels[index])))
    return records


def _audit_one_dataset(dataset_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if dataset_name not in DATASET_METADATA:
        raise ValueError(f"Dataset sem metadados de auditoria: {dataset_name}")

    metadata = DATASET_METADATA[dataset_name]
    source_path = config.DATA_RAW / metadata["source_file"]
    if not source_path.exists():
        raise FileNotFoundError(f"Arquivo original do dataset não encontrado: {source_path}")

    source_frame = pd.read_csv(source_path, sep="\t")
    source_summary, source_issues, _, _ = _analyze_records(
        dataset_name, "original", "all", source_frame
    )
    source_summary["input_file"] = _relative_path(source_path)
    source_summary["input_sha256"] = _sha256(source_path)

    split_summaries: dict[str, dict[str, Any]] = {}
    split_frames: dict[str, pd.DataFrame] = {}
    canonical_by_split: dict[str, list[str | None]] = {}
    labels_by_split: dict[str, np.ndarray] = {}
    all_issues = list(source_issues)

    for split_name in SPLITS:
        csv_path = config.DATA_RAW / dataset_name / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Arquivo do split não encontrado: {csv_path}")
        frame = pd.read_csv(csv_path)
        summary, issues, canonical_smiles, raw_labels = _analyze_records(
            dataset_name, "split", split_name, frame
        )
        summary["input_file"] = _relative_path(csv_path)
        summary["input_sha256"] = _sha256(csv_path)

        classical = _load_classical_artifact(
            config.DATA_PROCESSED / dataset_name / "classical" / f"{split_name}.npz"
        )
        graph = _load_graph_artifact(
            config.DATA_PROCESSED / dataset_name / "graph" / f"{split_name}.pt"
        )
        expected_labels = raw_labels[
            np.array([value is not None for value in canonical_smiles])
        ].tolist()
        classical_labels = classical.pop("labels", [])
        graph_labels = graph.pop("labels", [])
        summary["classical"] = classical
        summary["graph"] = graph
        summary["classical_labels_match_raw"] = (
            _labels_match(classical_labels, expected_labels)
            if classical["status"] == "present"
            else None
        )
        summary["graph_labels_match_raw"] = (
            _labels_match(graph_labels, expected_labels)
            if graph["status"] == "present"
            else None
        )
        summary["effective_count_both_formats"] = (
            classical["molecule_count"]
            if (
                classical["status"] == "present"
                and graph["status"] == "present"
                and classical["molecule_count"] == graph["molecule_count"]
                and summary["classical_labels_match_raw"] is True
                and summary["graph_labels_match_raw"] is True
            )
            else None
        )

        for issue in issues:
            all_issues.append(issue)
        split_summaries[split_name] = summary
        split_frames[split_name] = frame
        canonical_by_split[split_name] = canonical_smiles
        labels_by_split[split_name] = raw_labels

    concatenated_splits = pd.concat(
        [split_frames[name] for name in SPLITS], ignore_index=True
    )
    split_ids_equal_source = None
    if ID_COLUMN in source_frame.columns and ID_COLUMN in concatenated_splits.columns:
        source_ids = Counter(source_frame[ID_COLUMN].dropna().astype(str))
        split_ids = Counter(concatenated_splits[ID_COLUMN].dropna().astype(str))
        split_ids_equal_source = source_ids == split_ids

    cross_split_records = _records_by_canonical(canonical_by_split, labels_by_split)
    cross_split_structures = {
        canonical: records
        for canonical, records in cross_split_records.items()
        if len({record[0] for record in records}) > 1
    }
    cross_split_label_conflicts = sum(
        len({record[2] for record in records if np.isfinite(record[2])}) > 1
        for records in cross_split_structures.values()
    )
    for records in cross_split_structures.values():
        for split_name, row_index, _ in records:
            frame = split_frames[split_name]
            record_id = (
                frame.at[row_index, ID_COLUMN]
                if ID_COLUMN in frame.columns and pd.notna(frame.at[row_index, ID_COLUMN])
                else ""
            )
            all_issues.append(
                {
                    "dataset": dataset_name,
                    "scope": "cross_split",
                    "split": split_name,
                    "record_index": row_index + 1,
                    "record_id": record_id,
                    "issue": "canonical_molecule_appears_in_multiple_splits",
                    "duplicate_of_record_index": "",
                    "smiles": frame.at[row_index, SMILES_COLUMN],
                    "label": frame.at[row_index, LABEL_COLUMN],
                }
            )

    report = {
        "dataset": dataset_name,
        "source_dataset_file": {
            "path": _relative_path(source_path),
            "sha256": _sha256(source_path),
            "records": source_summary,
        },
        "label_semantics": {
            key: metadata[key]
            for key in (
                "positive_label",
                "negative_label",
                "positive_label_meaning",
                "interpretation_note",
                "references",
            )
        },
        "split_configuration": {
            "method": config.SPLIT_METHOD,
            "fractions": list(config.SPLIT_FRACTIONS),
            "random_seed": config.RANDOM_SEED,
            "split_files_cover_source_ids_exactly": split_ids_equal_source,
        },
        "cross_split_canonical_molecule_overlap": {
            "unique_structures_in_multiple_splits": len(cross_split_structures),
            "duplicate_records_across_splits": sum(
                len(records) - 1 for records in cross_split_structures.values()
            ),
            "structures_with_conflicting_labels": int(cross_split_label_conflicts),
        },
        "splits": split_summaries,
    }
    return report, all_issues


def _summary_csv_rows(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for report in reports:
        source = report["source_dataset_file"]["records"]
        rows.append(
            {
                **{field: source.get(field, "") for field in SUMMARY_FIELDS},
                "positive_label_meaning": report["label_semantics"][
                    "positive_label_meaning"
                ],
            }
        )
        for summary in report["splits"].values():
            classical = summary["classical"]
            graph = summary["graph"]
            rows.append(
                {
                    **{field: summary.get(field, "") for field in SUMMARY_FIELDS},
                    "classical_molecule_count": classical.get("molecule_count", ""),
                    "classical_feature_count": classical.get("feature_count", ""),
                    "classical_class_0_count": classical.get("class_counts", {}).get(
                        "0", ""
                    ),
                    "classical_class_1_count": classical.get("class_counts", {}).get(
                        "1", ""
                    ),
                    "classical_labels_match_raw": summary[
                        "classical_labels_match_raw"
                    ],
                    "graph_molecule_count": graph.get("molecule_count", ""),
                    "graph_class_0_count": graph.get("class_counts", {}).get("0", ""),
                    "graph_class_1_count": graph.get("class_counts", {}).get("1", ""),
                    "graph_labels_match_raw": summary["graph_labels_match_raw"],
                    "effective_count_both_formats": summary[
                        "effective_count_both_formats"
                    ],
                    "positive_label_meaning": report["label_semantics"][
                        "positive_label_meaning"
                    ],
                }
            )
    return rows


def audit_datasets(
    dataset_names: list[str] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Audita fontes, splits e artefatos pré-processados e salva JSON/CSV."""
    selected_datasets = dataset_names or list(config.DATASETS)
    if not selected_datasets:
        raise ValueError("Nenhum dataset foi selecionado para auditoria.")

    generated_at = datetime.now(timezone.utc).isoformat()
    reports = []
    issues = []
    for dataset_name in selected_datasets:
        report, dataset_issues = _audit_one_dataset(dataset_name)
        reports.append(report)
        issues.extend(dataset_issues)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_audit.json"
    summary_csv_path = output_dir / "dataset_audit_summary.csv"
    issues_csv_path = output_dir / "dataset_audit_issues.csv"
    full_report = {
        "generated_at_utc": generated_at,
        "project_root": str(config.BASE_DIR.resolve()),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "rdkit": rdBase.rdkitVersion,
            "torch": torch.__version__,
            "torch_geometric": _package_version("torch-geometric"),
        },
        "datasets": reports,
    }
    json_path.write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    with summary_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS + ["positive_label_meaning"])
        writer.writeheader()
        writer.writerows(_summary_csv_rows(reports))

    with issues_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ISSUE_FIELDS)
        writer.writeheader()
        writer.writerows(issues)

    return {
        "json": json_path,
        "summary_csv": summary_csv_path,
        "issues_csv": issues_csv_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audita qualidade, rótulos e pré-processamento dos datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASET_METADATA),
        default=list(config.DATASETS),
        help="Datasets para auditar (padrão: todos os configurados).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório dos relatórios (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    output_paths = audit_datasets(args.datasets, args.output_dir)
    for report_type, path in output_paths.items():
        print(f"{report_type}: {path}")


if __name__ == "__main__":
    main()
