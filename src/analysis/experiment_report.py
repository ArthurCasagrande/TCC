import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config

PREDICTIVE_TABLE_FIELDS = (
    "dataset_id",
    "dataset",
    "model_id",
    "model",
    "representation",
    "experiment_id",
    "n_runs",
    "average_precision_mean",
    "average_precision_std",
    "bedroc_mean",
    "bedroc_std",
    "bedroc_alpha",
    "ef_mean",
    "ef_std",
    "ef_fraction",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "pr_auc_std",
)

COMPUTATIONAL_TABLE_FIELDS = (
    "dataset_id",
    "dataset",
    "model_id",
    "model",
    "experiment_id",
    "n_runs",
    "hardware",
    "device_name",
    "optimization_time_sec_mean",
    "optimization_time_sec_std",
    "optimization_ram_peak_mb_mean",
    "optimization_ram_peak_mb_std",
    "optimization_vram_peak_mb_mean",
    "optimization_vram_peak_mb_std",
    "training_time_sec_mean",
    "training_time_sec_std",
    "training_ram_peak_mb_mean",
    "training_ram_peak_mb_std",
    "training_vram_peak_mb_mean",
    "training_vram_peak_mb_std",
    "inference_time_ms_per_1000_mean",
    "inference_time_ms_per_1000_std",
    "inference_ram_peak_mb_mean",
    "inference_ram_peak_mb_std",
    "inference_vram_peak_mb_mean",
    "inference_vram_peak_mb_std",
)

COMPUTATIONAL_SOURCE_FIELDS = COMPUTATIONAL_TABLE_FIELDS + (
    "pipeline_ram_peak_mb_mean",
    "pipeline_ram_peak_mb_std",
    "pipeline_vram_peak_mb_mean",
    "pipeline_vram_peak_mb_std",
)

PREDICTION_FIELDS = (
    "dataset_id",
    "model_id",
    "experiment_id",
    "run",
    "record_index",
    "smiles",
    "true_label",
    "predicted_probability",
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo necessário não encontrado: {path}")
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"O conteúdo de {path} deve ser um objeto JSON.")
    return value


def _statistics(values: list[float], decimals: int) -> tuple[str, str]:
    numeric = np.asarray(values, dtype=float)
    if numeric.size == 0 or not np.isfinite(numeric).all():
        raise ValueError(
            "Não é possível resumir valores vazios ou não finitos.")
    mean = float(numeric.mean())
    std = float(numeric.std(ddof=1)) if numeric.size > 1 else None
    mean_text = f"{mean:.{decimals}f}"
    std_text = f"{std:.{decimals}f}" if std is not None else ""
    return mean_text, std_text


def _resource_value(resources: dict[str, Any], key: str,
                    run_number: int) -> float:
    if key not in resources:
        raise ValueError(
            f"Métrica de recurso '{key}' ausente na run {run_number}.")
    value = float(resources[key])
    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"Métrica de recurso '{key}' inválida na run {run_number}: {value}."
        )
    return value


def _write_csv(path: Path, fields: tuple[str, ...],
               rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _experiment_report_rows(
    experiment_dir: Path,
) -> tuple[
        dict[str, Any],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
]:
    metadata = _read_json(experiment_dir / "experiment.json")
    summary = _read_json(experiment_dir / "summary.json")
    if metadata.get("status") != "completed":
        raise ValueError(
            f"O experimento em {experiment_dir} não está marcado como concluído."
        )

    dataset_id = str(metadata.get("dataset", ""))
    model_id = str(metadata.get("model", ""))
    if dataset_id not in config.DATASETS:
        raise ValueError(f"Dataset não suportado no experimento: {dataset_id}")
    if model_id not in config.MODELS:
        raise ValueError(f"Modelo não suportado no experimento: {model_id}")
    if summary.get("dataset") != dataset_id or summary.get(
            "model") != model_id:
        raise ValueError(
            "Os metadados e o resumo não descrevem o mesmo experimento.")
    experiment_id = str(metadata.get("experiment_id", ""))
    if not experiment_id or summary.get("experiment_id") != experiment_id:
        raise ValueError("experiment_id ausente ou divergente nos artefatos.")

    runs = summary.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("O resumo do experimento não contém runs.")
    if len(runs) != int(metadata.get("runs", -1)):
        raise ValueError("O número de runs não corresponde aos metadados.")
    run_numbers = [int(run.get("run", -1)) for run in runs]
    if set(run_numbers) != set(range(1, len(runs) + 1)):
        raise ValueError("O resumo não contém exatamente uma entrada por run.")

    gpu_names = [
        str(gpu["name"])
        for gpu in _read_json(experiment_dir /
                              "hardware.json").get("gpus", [])
        if gpu.get("name")
    ]
    run_devices: list[bool] = []
    optimization_times: list[float] = []
    training_times: list[float] = []
    inference_times: list[float] = []
    optimization_ram_peaks: list[float] = []
    optimization_vram_peaks: list[float] = []
    training_ram_peaks: list[float] = []
    training_vram_peaks: list[float] = []
    inference_ram_peaks: list[float] = []
    inference_vram_peaks: list[float] = []
    pipeline_ram_peaks: list[float] = []
    pipeline_vram_peaks: list[float] = []
    predictive_values: dict[str, list[float]] = {
        "average_precision": [],
        "bedroc": [],
        "ef": [],
        "roc_auc": [],
        "pr_auc": [],
    }
    prediction_rows: list[dict[str, Any]] = []

    for run in runs:
        run_number = int(run["run"])
        inference = run.get("inference", {})
        training = run.get("training", {})
        optimization = run.get("optimization", {})
        inference_metrics = inference.get("metrics", {})
        inference_resources = inference.get("resources", {})
        training_resources = training.get("resources", {})
        resource_stages = (
            optimization,
            training_resources,
            inference_resources,
        )

        for metric_name in predictive_values:
            if metric_name not in inference_metrics:
                raise ValueError(
                    f"Métrica '{metric_name}' ausente na run {run_number}.")
            metric_value = float(inference_metrics[metric_name])
            if not np.isfinite(metric_value):
                raise ValueError(
                    f"Métrica '{metric_name}' não finita na run {run_number}.")
            predictive_values[metric_name].append(metric_value)

        optimization_times.append(
            _resource_value(optimization, "elapsed_time_sec", run_number)
        )
        training_times.append(
            _resource_value(
                training_resources, "elapsed_time_sec", run_number
            )
        )
        inference_times.append(
            _resource_value(inference_resources, "infer_time_1k_ms",
                            run_number))
        optimization_ram_peaks.append(
            _resource_value(optimization, "ram_peak_mb", run_number)
        )
        optimization_vram_peaks.append(
            _resource_value(optimization, "vram_peak_mb", run_number)
        )
        training_ram_peaks.append(
            _resource_value(training_resources, "ram_peak_mb", run_number)
        )
        training_vram_peaks.append(
            _resource_value(training_resources, "vram_peak_mb", run_number)
        )
        inference_ram_peaks.append(
            _resource_value(inference_resources, "ram_peak_mb", run_number)
        )
        inference_vram_peaks.append(
            _resource_value(inference_resources, "vram_peak_mb", run_number)
        )
        pipeline_ram_peaks.append(
            max(
                _resource_value(stage, "ram_peak_mb", run_number)
                for stage in resource_stages
            )
        )
        pipeline_vram_peaks.append(
            max(
                _resource_value(stage, "vram_peak_mb", run_number)
                for stage in resource_stages
            )
        )
        run_devices.append(
            any(
                _resource_value(stage, "vram_peak_delta_mb", run_number) > 0
                for stage in resource_stages))

        if dataset_id in config.DATASETS:
            prediction_path_value = run.get("test_predictions_path")
            if not prediction_path_value:
                raise ValueError(
                    f"Caminho de predições de teste ausente na run {run_number}."
                )
            prediction_path = Path(prediction_path_value)
            if not prediction_path.is_absolute():
                prediction_path = experiment_dir / prediction_path
            if not prediction_path.is_file():
                raise FileNotFoundError(
                    f"Predições de teste da run {run_number} não encontradas: "
                    f"{prediction_path}")
            predictions = pd.read_csv(prediction_path)
            required_columns = {
                "record_index",
                "smiles",
                "true_label",
                "predicted_probability",
            }
            missing = required_columns - set(predictions.columns)
            if missing:
                raise ValueError(f"{prediction_path} não contém as colunas: "
                                 f"{', '.join(sorted(missing))}")
            labels = pd.to_numeric(predictions["true_label"], errors="coerce")
            probabilities = pd.to_numeric(predictions["predicted_probability"],
                                          errors="coerce")
            if (labels.isna().any() or not labels.isin([0, 1]).all()
                    or probabilities.isna().any() or
                    not np.isfinite(probabilities.to_numpy(dtype=float)).all()
                    or not probabilities.between(0, 1).all()):
                raise ValueError(
                    f"Rótulos ou probabilidades inválidos em {prediction_path}."
                )
            if predictions["record_index"].duplicated().any():
                raise ValueError(
                    f"Índices de registros repetidos em {prediction_path}.")
            prediction_rows.extend({
                "dataset_id":
                dataset_id,
                "model_id":
                model_id,
                "experiment_id":
                experiment_id,
                "run":
                run_number,
                "record_index":
                int(row.record_index),
                "smiles":
                str(row.smiles),
                "true_label":
                int(row.true_label),
                "predicted_probability":
                f"{float(row.predicted_probability):.10f}",
            } for row in predictions.itertuples(index=False))

    hardware_values = set(run_devices)
    if len(hardware_values) > 1:
        hardware = "Misto"
        device_name = "CPU e GPU"
    elif hardware_values == {True}:
        hardware = "GPU"
        device_name = ", ".join(sorted(set(gpu_names))) or "GPU"
    else:
        hardware = "CPU"
        device_name = "CPU"

    representation = (f"ECFP4 ({config.FP_LENGTH}-bit)"
                      if model_id in {"xgb", "mlp"} else "Grafo (GINE)")
    predictive_row: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset": _DATASET_LABELS[dataset_id],
        "model_id": model_id,
        "model": _MODEL_LABELS[model_id],
        "representation": representation,
        "experiment_id": experiment_id,
        "n_runs": len(runs),
    }
    for metric_name, output_name, decimals in (
        ("average_precision", "average_precision", 4),
        ("bedroc", "bedroc", 4),
        ("ef", "ef", 2),
        ("roc_auc", "roc_auc", 4),
        ("pr_auc", "pr_auc", 4),
    ):
        mean, std = _statistics(predictive_values[metric_name], decimals)
        predictive_row[f"{output_name}_mean"] = mean
        predictive_row[f"{output_name}_std"] = std
    predictive_row["bedroc_alpha"] = f"{config.BEDROC_ALPHA:g}"
    predictive_row["ef_fraction"] = f"{config.EF_FRACTION:g}"

    computational_row: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset": _DATASET_LABELS[dataset_id],
        "model_id": model_id,
        "model": _MODEL_LABELS[model_id],
        "experiment_id": experiment_id,
        "n_runs": len(runs),
        "hardware": hardware,
        "device_name": device_name,
    }
    for values, output_name, decimals in (
        (optimization_times, "optimization_time_sec", 2),
        (optimization_ram_peaks, "optimization_ram_peak_mb", 2),
        (optimization_vram_peaks, "optimization_vram_peak_mb", 2),
        (training_times, "training_time_sec", 2),
        (training_ram_peaks, "training_ram_peak_mb", 2),
        (training_vram_peaks, "training_vram_peak_mb", 2),
        (inference_times, "inference_time_ms_per_1000", 2),
        (inference_ram_peaks, "inference_ram_peak_mb", 2),
        (inference_vram_peaks, "inference_vram_peak_mb", 2),
        (pipeline_ram_peaks, "pipeline_ram_peak_mb", 2),
        (pipeline_vram_peaks, "pipeline_vram_peak_mb", 2),
    ):
        mean, std = _statistics(values, decimals)
        computational_row[f"{output_name}_mean"] = mean
        computational_row[f"{output_name}_std"] = std

    return metadata, [predictive_row], [computational_row], prediction_rows


def generate_experiment_sources(experiment_dir: Path) -> dict[str, Path]:
    """Gera CSVs-resumo e as predições necessárias às curvas PR."""
    experiment_dir = experiment_dir.resolve()
    metadata, predictive_rows, computational_rows, prediction_rows = (
        _experiment_report_rows(experiment_dir))
    dataset_id = str(metadata["dataset"])
    model_id = str(metadata["model"])
    experiment_id = str(metadata["experiment_id"])
    file_prefix = f"{dataset_id}__{model_id}__{experiment_id}"

    paths = {
        "predictive_table":
        experiment_dir / f"{file_prefix}__predictive_table.csv",
        "computational_table":
        experiment_dir / f"{file_prefix}__computational_table.csv",
    }
    _write_csv(paths["predictive_table"], PREDICTIVE_TABLE_FIELDS,
               predictive_rows)
    _write_csv(
        paths["computational_table"],
        COMPUTATIONAL_SOURCE_FIELDS,
        computational_rows,
    )
    paths["pr_curve_source"] = (experiment_dir /
                                f"{file_prefix}__pr_curve_source.csv")
    _write_csv(paths["pr_curve_source"], PREDICTION_FIELDS, prediction_rows)
    config.EXPERIMENT_REPORT_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=
        "Gera CSVs de tabelas e dados de curva PR para um experimento.")
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help=
        "Pasta concluída do experimento, contendo experiment.json e summary.json.",
    )
    args = parser.parse_args()
    outputs = generate_experiment_sources(args.experiment_dir)
    print("CSVs de fonte gerados:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
