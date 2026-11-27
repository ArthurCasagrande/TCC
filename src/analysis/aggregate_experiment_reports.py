import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_curve

import config
from src.analysis.experiment_report import (
    COMPUTATIONAL_TABLE_FIELDS,
    COMPUTATIONAL_SOURCE_FIELDS,
    PREDICTIVE_TABLE_FIELDS,
)

_DATASET_LABELS = {
    "HIV": "HIV",
    "SARSCoV2_InVitro": "SARS-CoV-2 In Vitro",
}
_MODEL_LABELS = {
    "xgb": "XGBoost",
    "mlp": "MLP",
    "gin": "GIN",
}
_MODEL_MARKERS = {"xgb": "o", "mlp": "s", "gin": "^"}
_DATASET_COLORS = {"HIV": "#1f77b4", "SARSCoV2_InVitro": "#ff7f0e"}
_EXPECTED_COMBINATIONS = {(dataset, model)
                          for dataset in config.DATASETS
                          for model in config.MODELS}


def _read_single_row_files(
        input_dir: Path, suffix: str,
        required_fields: tuple[str,
                               ...]) -> dict[tuple[str, str], dict[str, Any]]:
    files = sorted(input_dir.glob(f"*__{suffix}.csv"))
    if not files:
        raise FileNotFoundError(
            f"Nenhum arquivo '*__{suffix}.csv' encontrado em {input_dir}.")

    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for path in files:
        frame = pd.read_csv(path)
        missing = set(required_fields) - set(frame.columns)
        if missing:
            raise ValueError(f"{path} não contém as colunas necessárias: "
                             f"{', '.join(sorted(missing))}")
        if len(frame) != 1:
            raise ValueError(f"{path} deve conter exatamente uma linha.")
        row = frame.iloc[0].to_dict()
        key = (str(row["dataset_id"]), str(row["model_id"]))
        if key not in _EXPECTED_COMBINATIONS:
            raise ValueError(
                f"Combinação dataset/modelo não suportada em {path}: {key}")
        if key in rows:
            raise ValueError(
                f"Há mais de um CSV '{suffix}' para {key}. "
                "Remova resultados de smoke tests ou duplicatas da pasta de entrada."
            )
        rows[key] = row
    return rows


def _validate_complete_inputs(
    predictive_rows: dict[tuple[str, str], dict[str, Any]],
    computational_rows: dict[tuple[str, str], dict[str, Any]],
) -> None:
    for label, rows in (
        ("tabelas preditivas", predictive_rows),
        ("tabelas computacionais", computational_rows),
    ):
        missing = _EXPECTED_COMBINATIONS - set(rows)
        extra = set(rows) - _EXPECTED_COMBINATIONS
        if missing or extra:
            missing_text = ", ".join(f"{dataset}/{model}"
                                     for dataset, model in sorted(missing))
            extra_text = ", ".join(f"{dataset}/{model}"
                                   for dataset, model in sorted(extra))
            details = []
            if missing_text:
                details.append(f"faltando: {missing_text}")
            if extra_text:
                details.append(f"inesperado: {extra_text}")
            raise ValueError(
                f"Conjunto incompleto de {label} ({'; '.join(details)}). "
                "São necessárias as seis combinações de dataset e modelo.")

    for key in _EXPECTED_COMBINATIONS:
        predictive = predictive_rows[key]
        computational = computational_rows[key]
        if predictive["experiment_id"] != computational["experiment_id"]:
            raise ValueError(
                f"Os CSVs preditivo e computacional de {key} vêm de experimentos "
                "diferentes.")


def _format_table_value(value: Any, decimals: int) -> str:
    numeric = float(value)
    if not np.isfinite(numeric):
        raise ValueError(f"Valor não finito encontrado na tabela: {value}")
    return f"{numeric:.{decimals}f}"


def _consolidated_rows(
    rows: dict[tuple[str, str], dict[str, Any]],
    fields: tuple[str, ...],
    format_rules: dict[str, int],
) -> list[dict[str, Any]]:
    result = []
    for dataset_id in config.DATASETS:
        for model_id in config.MODELS:
            row = dict(rows[(dataset_id, model_id)])
            for name, decimals in format_rules.items():
                if row.get(name, "") == "" or pd.isna(row.get(name)):
                    row[name] = ""
                else:
                    row[name] = _format_table_value(row[name], decimals)
            result.append({field: row.get(field, "") for field in fields})
    return result


def _write_csv(path: Path, fields: tuple[str, ...],
               rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _numeric(row: dict[str, Any], column: str) -> float:
    value = float(row[column])
    if not np.isfinite(value):
        raise ValueError(f"Valor não finito na coluna '{column}': {value}")
    return value


def _frontier(records: list[dict[str, Any]],
              cost_column: str) -> list[dict[str, Any]]:
    points = []
    for dataset_id in config.DATASETS:
        dataset_records = [
            row for row in records if row["dataset_id"] == dataset_id
        ]
        for candidate in dataset_records:
            candidate_cost = _numeric(candidate, cost_column)
            candidate_ap = _numeric(candidate, "average_precision_mean")
            is_dominated = any(
                _numeric(other, cost_column) <= candidate_cost
                and _numeric(other, "average_precision_mean") >= candidate_ap
                and (_numeric(other, cost_column) < candidate_cost or _numeric(
                    other, "average_precision_mean") > candidate_ap)
                for other in dataset_records if other is not candidate)
            if not is_dominated:
                points.append(candidate)
    return points


def _save_pareto_plot(
    rows: list[dict[str, Any]],
    output_dir: Path,
    cost_column: str,
    title: str,
    x_label: str,
    file_stem: str,
) -> None:
    visible_rows = [
        row for row in rows if np.isfinite(_numeric(row, cost_column))
        and _numeric(row, cost_column) > 0
    ]
    figure, axis = plt.subplots(figsize=(9, 6))
    if not visible_rows:
        axis.text(
            0.5,
            0.5,
            "Não há valores positivos de custo para comparar.",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    else:
        x_values = [_numeric(row, cost_column) for row in visible_rows]
        if max(x_values) / min(x_values) >= 10:
            axis.set_xscale("log")

        for row in visible_rows:
            dataset_id = row["dataset_id"]
            model_id = row["model_id"]
            x_value = _numeric(row, cost_column)
            y_value = _numeric(row, "average_precision_mean")
            axis.scatter(
                x_value,
                y_value,
                marker=_MODEL_MARKERS[model_id],
                color=_DATASET_COLORS[dataset_id],
                s=85,
                zorder=3,
            )
            axis.annotate(
                f"{_DATASET_LABELS[dataset_id]} — {_MODEL_LABELS[model_id]}",
                (x_value, y_value),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8,
            )

        for dataset_id in config.DATASETS:
            frontier = [
                row for row in _frontier(visible_rows, cost_column)
                if row["dataset_id"] == dataset_id
            ]
            frontier.sort(key=lambda row: _numeric(row, cost_column))
            if len(frontier) > 1:
                axis.plot(
                    [_numeric(row, cost_column) for row in frontier],
                    [
                        _numeric(row, "average_precision_mean")
                        for row in frontier
                    ],
                    color=_DATASET_COLORS[dataset_id],
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.75,
                    zorder=2,
                )

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Average Precision (AP)")
    axis.set_ylim(0, 1.02)
    axis.grid(True, which="both", linestyle=":", alpha=0.45)

    model_legend = axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=_MODEL_MARKERS[model_id],
                color="black",
                linestyle="None",
                label=_MODEL_LABELS[model_id],
            ) for model_id in config.MODELS
        ],
        title="Modelo",
        loc="best",
    )
    axis.add_artist(model_legend)
    axis.legend(
        handles=[
            Patch(
                facecolor=_DATASET_COLORS[dataset_id],
                label=_DATASET_LABELS[dataset_id],
            ) for dataset_id in config.DATASETS
        ],
        title="Dataset",
        loc="lower right",
    )
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf"):
        figure.savefig(
            output_dir / f"{file_stem}.{extension}",
            bbox_inches="tight",
        )
    plt.close(figure)


def _save_pr_auc_plot(rows: list[dict[str, Any]], output_dir: Path) -> None:
    model_ids = list(config.MODELS)
    dataset_ids = list(config.DATASETS)
    x_positions = np.arange(len(model_ids), dtype=float)
    bar_width = 0.36
    figure, axis = plt.subplots(figsize=(8, 6))

    for dataset_index, dataset_id in enumerate(dataset_ids):
        subset = {
            row["model_id"]: row
            for row in rows if row["dataset_id"] == dataset_id
        }
        offset = (dataset_index - (len(dataset_ids) - 1) / 2) * bar_width
        values = [
            _numeric(subset[model_id], "pr_auc_mean") for model_id in model_ids
        ]
        errors = []
        for model_id in model_ids:
            error = subset[model_id].get("pr_auc_std")
            errors.append(
                0.0 if pd.isna(error) or error == "" else float(error))
        axis.bar(
            x_positions + offset,
            values,
            bar_width,
            yerr=errors,
            capsize=3,
            color=_DATASET_COLORS[dataset_id],
            label=_DATASET_LABELS[dataset_id],
        )

    axis.set(
        title="PR-AUC por modelo e dataset",
        ylabel="PR-AUC",
        xticks=x_positions,
        xticklabels=[_MODEL_LABELS[model_id] for model_id in model_ids],
        ylim=(0, 1.02),
    )
    axis.grid(True, axis="y", linestyle=":", alpha=0.45)
    axis.legend(title="Dataset")
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf"):
        figure.savefig(
            output_dir / f"pr_auc_comparison.{extension}",
            bbox_inches="tight",
        )
    plt.close(figure)


def _load_pr_sources(input_dir: Path, ) -> dict[tuple[str, str], pd.DataFrame]:
    files = sorted(input_dir.glob("*__pr_curve_source.csv"))
    result: dict[tuple[str, str], pd.DataFrame] = {}
    for path in files:
        frame = pd.read_csv(path)
        required = {
            "dataset_id",
            "model_id",
            "experiment_id",
            "run",
            "record_index",
            "true_label",
            "predicted_probability",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} não contém as colunas necessárias: "
                             f"{', '.join(sorted(missing))}")
        if frame.empty:
            raise ValueError(f"O arquivo de predições está vazio: {path}")
        frame["run"] = pd.to_numeric(frame["run"], errors="raise")
        frame["record_index"] = pd.to_numeric(frame["record_index"],
                                              errors="raise")
        if (frame["run"].isna().any() or frame["record_index"].isna().any()
                or frame.duplicated(["run", "record_index"]).any()):
            raise ValueError(
                f"Runs ou índices de registros inválidos/repetidos em {path}.")
        dataset_ids = set(frame["dataset_id"].astype(str))
        model_ids = set(frame["model_id"].astype(str))
        experiment_ids = set(frame["experiment_id"].astype(str))
        if len(dataset_ids) != 1 or len(model_ids) != 1 or len(
                experiment_ids) != 1:
            raise ValueError(
                f"{path} mistura datasets, modelos ou experimentos.")
        dataset_id = next(iter(dataset_ids))
        model_id = next(iter(model_ids))
        key = (dataset_id, model_id)
        if key not in _EXPECTED_COMBINATIONS:
            raise ValueError(f"Fonte de curva PR inesperada em {path}: {key}")
        if key in result:
            raise ValueError(
                f"Mais de uma fonte de curva PR encontrada para {key}.")
        result[key] = frame
    missing = _EXPECTED_COMBINATIONS - set(result)
    if missing:
        missing_text = ", ".join(f"{dataset}/{model}"
                                 for dataset, model in sorted(missing))
        raise ValueError("Faltam fontes de predição para as curvas PR: "
                         f"{missing_text}.")
    return result


def _interpolated_curve(labels: np.ndarray, probabilities: np.ndarray,
                        recall_grid: np.ndarray) -> np.ndarray:
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    recall_ascending = recall[::-1]
    precision_ascending = precision[::-1]
    unique_recall = np.unique(recall_ascending)
    unique_precision = np.asarray(
        [
            precision_ascending[recall_ascending == recall_value].max()
            for recall_value in unique_recall
        ],
        dtype=float,
    )
    return np.interp(recall_grid, unique_recall, unique_precision)


def _save_pr_curve_plot(sources: dict[tuple[str, str], pd.DataFrame],
                        output_dir: Path, dataset_id: str) -> None:
    dataset_label = _DATASET_LABELS[dataset_id]
    recall_grid = np.linspace(0, 1, 201)
    figure, axis = plt.subplots(figsize=(8, 6))
    curve_rows = []
    baseline: float | None = None
    reference_labels: pd.DataFrame | None = None

    for model_id in config.MODELS:
        frame = sources[(dataset_id, model_id)].copy()
        frame["run"] = pd.to_numeric(frame["run"], errors="raise")
        frame["record_index"] = pd.to_numeric(frame["record_index"],
                                              errors="raise")
        frame["true_label"] = pd.to_numeric(frame["true_label"],
                                            errors="raise")
        frame["predicted_probability"] = pd.to_numeric(
            frame["predicted_probability"], errors="raise")
        curves = []
        for run_number, run_frame in frame.groupby("run", sort=True):
            run_frame = run_frame.sort_values("record_index")
            labels = run_frame["true_label"].to_numpy(dtype=int)
            probabilities = run_frame["predicted_probability"].to_numpy(
                dtype=float)
            if labels.size == 0 or not np.isin(labels, [0, 1]).all():
                raise ValueError(
                    f"Rótulos inválidos na curva {dataset_label}/{model_id}.")
            if np.unique(labels).size != 2:
                raise ValueError(
                    f"A curva PR {dataset_label}/{model_id} requer as duas "
                    "classes em cada run.")
            if (not np.isfinite(probabilities).all()
                    or ((probabilities < 0) | (probabilities > 1)).any()):
                raise ValueError(f"Probabilidades inválidas na curva "
                                 f"{dataset_label}/{model_id}.")
            run_labels = pd.DataFrame({
                "record_index":
                run_frame["record_index"].to_numpy(),
                "true_label":
                labels,
            })
            if reference_labels is None:
                reference_labels = run_labels
            elif not reference_labels.equals(run_labels):
                raise ValueError(
                    f"Os modelos/runs de {dataset_label} não usam os mesmos "
                    "registros e rótulos de teste; não é possível sobrepor as "
                    "curvas PR.")
            prevalence = float(labels.mean())
            if baseline is None:
                baseline = prevalence
            elif not np.isclose(baseline, prevalence):
                raise ValueError(f"A prevalência positiva varia entre runs de "
                                 f"{dataset_label}.")
            curves.append(
                _interpolated_curve(labels, probabilities, recall_grid))

        curve_matrix = np.vstack(curves)
        mean_precision = curve_matrix.mean(axis=0)
        std_precision = (curve_matrix.std(axis=0, ddof=1)
                         if curve_matrix.shape[0] > 1 else
                         np.zeros_like(mean_precision))
        axis.plot(
            recall_grid,
            mean_precision,
            label=_MODEL_LABELS[model_id],
            linewidth=2,
        )
        if curve_matrix.shape[0] > 1:
            axis.fill_between(
                recall_grid,
                np.clip(mean_precision - std_precision, 0, 1),
                np.clip(mean_precision + std_precision, 0, 1),
                alpha=0.15,
            )
        curve_rows.extend({
            "dataset": dataset_label,
            "model": _MODEL_LABELS[model_id],
            "recall": f"{recall_value:.5f}",
            "mean_precision": f"{precision_value:.5f}",
            "precision_std": f"{std_value:.5f}",
            "n_runs": int(curve_matrix.shape[0]),
            "random_baseline": f"{baseline:.5f}",
        } for recall_value, precision_value, std_value in zip(
            recall_grid, mean_precision, std_precision))

    if baseline is None:
        raise ValueError(
            f"Não foi possível calcular a prevalência de {dataset_label}.")
    axis.axhline(
        baseline,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"Baseline aleatório ({baseline:.3f})",
    )
    axis.set(
        title=f"Curvas Precisão-Revocação — {dataset_label}",
        xlabel="Revocação (Recall)",
        ylabel="Precisão (Precision)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.grid(True, linestyle=":", alpha=0.45)
    axis.legend(loc="best")
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf"):
        figure.savefig(
            output_dir / f"pr_curves_{dataset_id}.{extension}",
            bbox_inches="tight",
        )
    plt.close(figure)
    _write_csv(
        output_dir / f"pr_curve_plot_data_{dataset_id}.csv",
        (
            "dataset",
            "model",
            "recall",
            "mean_precision",
            "precision_std",
            "n_runs",
            "random_baseline",
        ),
        curve_rows,
    )


def generate_aggregate_reports(
    input_dir: Path,
    output_dir: Path,
) -> dict[str, Path]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    input_dir.mkdir(parents=True, exist_ok=True)

    predictive_rows = _read_single_row_files(input_dir, "predictive_table",
                                             PREDICTIVE_TABLE_FIELDS)
    computational_rows = _read_single_row_files(input_dir,
                                                "computational_table",
                                                COMPUTATIONAL_SOURCE_FIELDS)
    _validate_complete_inputs(predictive_rows, computational_rows)
    pr_sources = _load_pr_sources(input_dir)
    for combination, frame in pr_sources.items():
        expected_experiment_id = predictive_rows[combination]["experiment_id"]
        if set(frame["experiment_id"].astype(str)) != {
                str(expected_experiment_id)
        }:
            raise ValueError(
                f"A fonte PR de {combination} não corresponde à tabela preditiva."
            )
        run_values = pd.to_numeric(frame["run"], errors="raise")
        expected_runs = int(predictive_rows[combination]["n_runs"])
        if set(run_values.unique()) != set(range(1, expected_runs + 1)):
            raise ValueError(
                f"A fonte PR de {combination} não contém as {expected_runs} "
                "runs registradas na tabela.")

    predictive_format_rules = {
        "average_precision_mean": 4,
        "average_precision_std": 4,
        "bedroc_mean": 4,
        "bedroc_std": 4,
        "ef_mean": 2,
        "ef_std": 2,
        "bedroc_alpha": 1,
        "ef_fraction": 2,
        "roc_auc_mean": 4,
        "roc_auc_std": 4,
        "pr_auc_mean": 4,
        "pr_auc_std": 4,
    }
    computational_format_rules = {
        "optimization_time_sec_mean": 2,
        "optimization_time_sec_std": 2,
        "optimization_ram_peak_mb_mean": 2,
        "optimization_ram_peak_mb_std": 2,
        "optimization_vram_peak_mb_mean": 2,
        "optimization_vram_peak_mb_std": 2,
        "training_time_sec_mean": 2,
        "training_time_sec_std": 2,
        "training_ram_peak_mb_mean": 2,
        "training_ram_peak_mb_std": 2,
        "training_vram_peak_mb_mean": 2,
        "training_vram_peak_mb_std": 2,
        "inference_time_ms_per_1000_mean": 2,
        "inference_time_ms_per_1000_std": 2,
        "inference_ram_peak_mb_mean": 2,
        "inference_ram_peak_mb_std": 2,
        "inference_vram_peak_mb_mean": 2,
        "inference_vram_peak_mb_std": 2,
    }
    predictive_table_rows = _consolidated_rows(predictive_rows,
                                               PREDICTIVE_TABLE_FIELDS,
                                               predictive_format_rules)
    computational_table_rows = _consolidated_rows(computational_rows,
                                                  COMPUTATIONAL_TABLE_FIELDS,
                                                  computational_format_rules)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictive_table_path = output_dir / "predictive_performance_all.csv"
    computational_table_path = output_dir / "computational_cost_all.csv"
    _write_csv(
        predictive_table_path,
        PREDICTIVE_TABLE_FIELDS,
        predictive_table_rows,
    )
    _write_csv(
        computational_table_path,
        COMPUTATIONAL_TABLE_FIELDS,
        computational_table_rows,
    )

    plot_rows = [{
        **predictive_rows[key],
        **computational_rows[key]
    } for key in sorted(
        _EXPECTED_COMBINATIONS,
        key=lambda item:
        (config.DATASETS.index(item[0]), list(config.MODELS).index(item[1])),
    )]
    for row in plot_rows:
        row["optimization_and_training_time_sec_mean"] = (
            _numeric(row, "optimization_time_sec_mean")
            + _numeric(row, "training_time_sec_mean")
        )
    plots = (
        (
            "training_time_sec_mean",
            "Desempenho preditivo vs. tempo de treino definitivo",
            "Tempo de treino definitivo (s)",
            "pareto_ap_vs_training_time",
        ),
        (
            "optimization_and_training_time_sec_mean",
            "Desempenho preditivo vs. otimização + treino definitivo",
            "Tempo de otimização + treino definitivo (s)",
            "pareto_ap_vs_optimization_and_training_time",
        ),
        (
            "pipeline_ram_peak_mb_mean",
            "Desempenho preditivo vs. pico máximo de RAM no pipeline",
            "Pico máximo de RAM no pipeline (MB)",
            "pareto_ap_vs_pipeline_ram_peak",
        ),
        (
            "pipeline_vram_peak_mb_mean",
            "Desempenho preditivo vs. pico máximo de VRAM no pipeline",
            "Pico máximo de VRAM no pipeline (MB; modelos sem alocação omitidos)",
            "pareto_ap_vs_pipeline_vram_peak",
        ),
    )
    for cost_column, title, x_label, file_stem in plots:
        _save_pareto_plot(plot_rows, output_dir, cost_column, title, x_label,
                          file_stem)
    for extension in ("svg", "pdf"):
        for stale_stem in (
            "pareto_ap_vs_ram_peak",
            "pareto_ap_vs_vram_peak",
            "pareto_ap_vs_optimization_ram_peak",
            "pareto_ap_vs_training_ram_peak",
            "pareto_ap_vs_optimization_vram_peak",
            "pareto_ap_vs_training_vram_peak",
        ):
            (output_dir / f"{stale_stem}.{extension}").unlink(
                missing_ok=True
            )

    _save_pr_auc_plot(plot_rows, output_dir)
    for dataset_id in config.DATASETS:
        _save_pr_curve_plot(pr_sources, output_dir, dataset_id)
    outputs = {
        "predictive_table": predictive_table_path,
        "computational_table": computational_table_path,
        "pareto_training_time_svg":
        output_dir / "pareto_ap_vs_training_time.svg",
        "pareto_training_time_pdf":
        output_dir / "pareto_ap_vs_training_time.pdf",
        "pareto_optimization_and_training_time_svg":
        output_dir / "pareto_ap_vs_optimization_and_training_time.svg",
        "pareto_optimization_and_training_time_pdf":
        output_dir / "pareto_ap_vs_optimization_and_training_time.pdf",
        "pareto_pipeline_ram_svg":
        output_dir / "pareto_ap_vs_pipeline_ram_peak.svg",
        "pareto_pipeline_ram_pdf":
        output_dir / "pareto_ap_vs_pipeline_ram_peak.pdf",
        "pareto_pipeline_vram_svg":
        output_dir / "pareto_ap_vs_pipeline_vram_peak.svg",
        "pareto_pipeline_vram_pdf":
        output_dir / "pareto_ap_vs_pipeline_vram_peak.pdf",
        "pr_auc_comparison_svg": output_dir / "pr_auc_comparison.svg",
        "pr_auc_comparison_pdf": output_dir / "pr_auc_comparison.pdf",
    }
    for dataset_id in config.DATASETS:
        suffix = dataset_id.lower()
        if dataset_id == "HIV":
            outputs[
                "pr_curves_svg"] = output_dir / f"pr_curves_{dataset_id}.svg"
            outputs[
                "pr_curves_pdf"] = output_dir / f"pr_curves_{dataset_id}.pdf"
            outputs["pr_curve_data"] = (output_dir /
                                        f"pr_curve_plot_data_{dataset_id}.csv")
        else:
            outputs[f"pr_curves_{suffix}_svg"] = (
                output_dir / f"pr_curves_{dataset_id}.svg")
            outputs[f"pr_curves_{suffix}_pdf"] = (
                output_dir / f"pr_curves_{dataset_id}.pdf")
            outputs[f"pr_curve_data_{suffix}"] = (
                output_dir / f"pr_curve_plot_data_{dataset_id}.csv")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        "Consolida seis combinações modelo/dataset e gera tabelas CSV e "
        "gráficos vetoriais para o TCC."))
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.EXPERIMENT_REPORT_INPUT_DIR,
        help="Pasta com os CSVs de fonte copiados dos experimentos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.AGGREGATED_EXPERIMENT_REPORTS_DIR,
        help="Pasta de saída para tabelas consolidadas e gráficos.",
    )
    args = parser.parse_args()
    outputs = generate_aggregate_reports(args.input_dir, args.output_dir)
    print("Tabelas e gráficos agregados gerados:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
