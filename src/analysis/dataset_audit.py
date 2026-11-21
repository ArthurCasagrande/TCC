import argparse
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

DATASET_INFO = {
    "HIV": {
        "source_file": "hiv.tab",
        "positive_meaning": (
            "Molécula classificada como ativa no ensaio de atividade contra HIV. "
            "Isso indica atividade experimental, não eficácia clínica."
        ),
    },
    "SARSCoV2_InVitro": {
        "source_file": "sarscov2_vitro_touret.tab",
        "positive_meaning": (
            "Molécula classificada como ativa no ensaio celular in vitro contra "
            "SARS-CoV-2. Isso indica atividade experimental, não eficácia clínica."
        ),
    },
}


def _read_dataset(dataset_name: str, split: str | None = None) -> pd.DataFrame:
    if dataset_name not in DATASET_INFO:
        raise ValueError(f"Dataset não suportado: {dataset_name}")

    if split is None:
        path = config.DATA_RAW / DATASET_INFO[dataset_name]["source_file"]
        separator = "\t"
    else:
        if split not in SPLITS:
            raise ValueError(f"Divisão desconhecida: {split}")
        path = config.DATA_RAW / dataset_name / f"{split}.csv"
        separator = ","

    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")

    frame = pd.read_csv(path, sep=separator)
    missing_columns = {SMILES_COLUMN, LABEL_COLUMN} - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path} não contém as colunas obrigatórias: "
            f"{', '.join(sorted(missing_columns))}"
        )
    return frame


def _class_counts(labels: Any) -> tuple[int, int]:
    numeric = pd.to_numeric(pd.Series(labels), errors="coerce")
    return int((numeric == 0).sum()), int((numeric == 1).sum())


def count_molecules_and_classes(dataset_name: str) -> dict[str, Any]:
    """Mostra e retorna o total de moléculas e a distribuição das classes."""
    frame = _read_dataset(dataset_name)
    class_0, class_1 = _class_counts(frame[LABEL_COLUMN])
    total = len(frame)
    result = {
        "dataset": dataset_name,
        "molecules": total,
        "class_0": class_0,
        "class_1": class_1,
        "class_0_percent": 100 * class_0 / total if total else 0.0,
        "class_1_percent": 100 * class_1 / total if total else 0.0,
        "positive_label_meaning": DATASET_INFO[dataset_name]["positive_meaning"],
    }

    print(f"\n{dataset_name} — conjunto original")
    print(f"Moléculas/registros: {total}")
    print(
        f"Classe 0 (negativa): {class_0} "
        f"({result['class_0_percent']:.2f}%)"
    )
    print(
        f"Classe 1 (positiva): {class_1} "
        f"({result['class_1_percent']:.2f}%)"
    )
    print(f"Significado do rótulo positivo: {result['positive_label_meaning']}")
    return result


def report_dataset_quality(dataset_name: str) -> dict[str, int]:
    """Reporta SMILES/rótulos ausentes ou inválidos e registros duplicados."""
    frame = _read_dataset(dataset_name)
    smiles = frame[SMILES_COLUMN]
    labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    missing_smiles = smiles.isna() | smiles.astype("string").str.strip().eq("")
    missing_labels = frame[LABEL_COLUMN].isna()
    invalid_labels = ~labels.isin([0, 1]) & labels.notna()

    valid_smiles = []
    for value in smiles:
        if pd.isna(value) or not str(value).strip():
            valid_smiles.append(None)
            continue
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(str(value))
        valid_smiles.append(
            Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            if molecule is not None
            else None
        )

    canonical = pd.Series(valid_smiles, dtype="string")
    nonempty_raw = smiles.astype("string").str.strip().replace("", pd.NA)
    result = {
        "records": len(frame),
        "missing_smiles": int(missing_smiles.sum()),
        "invalid_smiles": int((~missing_smiles & canonical.isna()).sum()),
        "missing_labels": int(missing_labels.sum()),
        "invalid_labels": int(invalid_labels.sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_smiles": int(nonempty_raw.dropna().duplicated().sum()),
        "duplicate_molecules": int(canonical.dropna().duplicated().sum()),
    }

    print(f"\n{dataset_name} — qualidade do conjunto original")
    print(f"SMILES ausentes: {result['missing_smiles']}")
    print(f"SMILES inválidos: {result['invalid_smiles']}")
    print(f"Rótulos ausentes: {result['missing_labels']}")
    print(f"Rótulos diferentes de 0/1: {result['invalid_labels']}")
    print(f"Linhas duplicadas: {result['duplicate_rows']}")
    print(f"SMILES repetidos: {result['duplicate_smiles']}")
    print(f"Moléculas repetidas após canonicalização: {result['duplicate_molecules']}")
    return result


def report_processed_splits(dataset_name: str) -> dict[str, dict[str, Any]]:
    """Mostra a distribuição de rótulos e moléculas após cada conversão."""
    if dataset_name not in DATASET_INFO:
        raise ValueError(f"Dataset não suportado: {dataset_name}")

    report: dict[str, dict[str, Any]] = {}
    print(f"\n{dataset_name} — divisões após pré-processamento")
    print(
        "Divisão | CSV (0/1) | ECFP4 (moléculas; 0/1) "
        "| Grafos (moléculas; 0/1)"
    )

    for split in SPLITS:
        frame = _read_dataset(dataset_name, split)
        raw_0, raw_1 = _class_counts(frame[LABEL_COLUMN])
        entry: dict[str, Any] = {
            "csv_molecules": len(frame),
            "csv_class_0": raw_0,
            "csv_class_1": raw_1,
            "ecfp4_molecules": None,
            "ecfp4_class_0": None,
            "ecfp4_class_1": None,
            "graph_molecules": None,
            "graph_class_0": None,
            "graph_class_1": None,
        }

        fp_path = config.DATA_PROCESSED / dataset_name / "classical" / f"{split}.npz"
        if fp_path.is_file():
            with np.load(fp_path, allow_pickle=False) as data:
                features = data["X"]
                labels = data["y"].reshape(-1)
            if features.ndim != 2 or features.shape[0] != labels.size:
                raise ValueError(f"Dimensões inconsistentes no arquivo {fp_path}")
            fp_0, fp_1 = _class_counts(labels)
            entry.update(
                ecfp4_molecules=int(features.shape[0]),
                ecfp4_class_0=fp_0,
                ecfp4_class_1=fp_1,
            )

        graph_path = config.DATA_PROCESSED / dataset_name / "graph" / f"{split}.pt"
        if graph_path.is_file():
            graphs = torch.load(graph_path, map_location="cpu", weights_only=True)
            graph_labels = [
                float(label)
                for graph in graphs
                for label in torch.as_tensor(graph["y"]).reshape(-1).tolist()
            ]
            graph_0, graph_1 = _class_counts(graph_labels)
            entry.update(
                graph_molecules=len(graphs),
                graph_class_0=graph_0,
                graph_class_1=graph_1,
            )

        report[split] = entry
        fp_text = (
            f"{entry['ecfp4_molecules']} "
            f"({entry['ecfp4_class_0']}/{entry['ecfp4_class_1']})"
            if entry["ecfp4_molecules"] is not None
            else "não encontrado"
        )
        graph_text = (
            f"{entry['graph_molecules']} "
            f"({entry['graph_class_0']}/{entry['graph_class_1']})"
            if entry["graph_molecules"] is not None
            else "não encontrado"
        )
        print(
            f"{split:7} | {len(frame)} ({raw_0}/{raw_1}) "
            f"| {fp_text} | {graph_text}"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume contagens, qualidade e pré-processamento dos datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_INFO),
        help="Dataset a analisar. Sem esta opção, analisa todos.",
    )
    args = parser.parse_args()
    dataset_names = [args.dataset] if args.dataset else list(config.DATASETS)

    for dataset_name in dataset_names:
        count_molecules_and_classes(dataset_name)
        report_dataset_quality(dataset_name)
        report_processed_splits(dataset_name)


if __name__ == "__main__":
    main()

# Para executar a análise, use o comando:
# ./venv/bin/python -m src.analysis.dataset_audit