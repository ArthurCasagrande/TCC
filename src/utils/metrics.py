import csv
from collections.abc import Mapping
from datetime import datetime, timezone
from math import exp, expm1
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

DEFAULT_EF_FRACTION = 0.05
DEFAULT_BEDROC_ALPHA = 20.0

RESULT_FIELDS = [
    "timestamp_utc",
    "model",
    "dataset",
    "evaluation_split",
    "average_precision",
    "ef",
    "ef_fraction",
    "bedroc",
    "bedroc_alpha",
    "roc_auc",
    "pr_auc",
    "train_time_sec",
    "train_ram_peak_mb",
    "train_vram_peak_mb",
    "infer_time_1k_ms",
    "infer_ram_peak_mb",
    "infer_vram_peak_mb",
]


def _calculate_bedroc(ranked_labels: np.ndarray, alpha: float) -> float:
    """Calcula BEDROC conforme a definição de RIE normalizado."""
    num_molecules = ranked_labels.size
    num_actives = int(ranked_labels.sum())
    active_fraction = num_actives / num_molecules
    active_ranks = np.flatnonzero(ranked_labels) + 1

    alpha_per_molecule = alpha / num_molecules
    normalization = (
        -expm1(-alpha)
        / num_molecules
        * exp(-alpha_per_molecule)
        / -expm1(-alpha_per_molecule)
    )
    rie = float(
        np.exp(-alpha * active_ranks / num_molecules).sum()
        / (num_actives * normalization)
    )
    rie_max = -expm1(-alpha * active_fraction) / (
        active_fraction * -expm1(-alpha)
    )
    rie_min = (
        exp(-alpha * (1 - active_fraction))
        * -expm1(-alpha * active_fraction)
        / (active_fraction * -expm1(-alpha))
    )

    return float((rie - rie_min) / (rie_max - rie_min))


def compute_predictive_metrics(
    y_true: Any,
    y_prob: Any,
    ef_fraction: float = DEFAULT_EF_FRACTION,
    bedroc_alpha: float = DEFAULT_BEDROC_ALPHA,
) -> dict[str, float]:
    """Calcula métricas de classificação e reconhecimento precoce para rótulos 0/1."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(y_prob, dtype=float)

    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("y_true e y_prob devem ser vetores unidimensionais.")
    if labels.size == 0:
        raise ValueError("y_true e y_prob não podem estar vazios.")
    if labels.size != probabilities.size:
        raise ValueError("y_true e y_prob devem ter o mesmo número de elementos.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_true deve conter apenas rótulos binários 0 e 1.")
    if not np.isfinite(probabilities).all():
        raise ValueError("y_prob deve conter apenas valores finitos.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("y_prob deve conter probabilidades entre 0 e 1.")
    if not 0 < ef_fraction <= 1:
        raise ValueError("ef_fraction deve estar no intervalo (0, 1].")
    if not np.isfinite(bedroc_alpha) or bedroc_alpha <= 0:
        raise ValueError("bedroc_alpha deve ser um valor finito positivo.")
    if bedroc_alpha > 700:
        raise ValueError("bedroc_alpha deve ser menor ou igual a 700.")
    if np.unique(labels).size != 2:
        raise ValueError("As métricas ROC-AUC e BEDROC requerem as duas classes.")

    labels = labels.astype(np.int8, copy=False)
    ranking = np.argsort(-probabilities, kind="stable")
    ranked_labels = labels[ranking]
    top_count = max(1, int(np.ceil(ef_fraction * labels.size)))
    prevalence = float(labels.mean())
    ef_value = float(ranked_labels[:top_count].mean() / prevalence)

    precision, recall, _ = precision_recall_curve(labels, probabilities)

    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "ef": ef_value,
        "ef_fraction": float(ef_fraction),
        "bedroc": _calculate_bedroc(ranked_labels, float(bedroc_alpha)),
        "bedroc_alpha": float(bedroc_alpha),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(auc(recall, precision)),
    }


def save_results_to_csv(
    csv_path: Path,
    model_name: str,
    dataset_name: str,
    pred_metrics: Mapping[str, float],
    train_metrics: Mapping[str, float],
    infer_metrics: Mapping[str, float],
    evaluation_split: str = "test",
) -> None:
    """Registra métricas e recursos de um experimento em uma linha CSV."""
    metric_fields = (
        "average_precision",
        "ef",
        "ef_fraction",
        "bedroc",
        "bedroc_alpha",
        "roc_auc",
        "pr_auc",
    )
    missing_metrics = {key for key in metric_fields if key not in pred_metrics}
    if missing_metrics:
        raise ValueError(
            f"Métricas preditivas ausentes: {', '.join(sorted(missing_metrics))}"
        )

    required_train = ("elapsed_time_sec", "ram_peak_mb", "vram_peak_mb")
    missing_train = [key for key in required_train if key not in train_metrics]
    if missing_train:
        raise ValueError(
            f"Métricas de treino ausentes: {', '.join(missing_train)}"
        )

    required_infer = (
        "infer_time_1k_ms",
        "ram_peak_mb",
        "vram_peak_mb",
    )
    missing_infer = [key for key in required_infer if key not in infer_metrics]
    if missing_infer:
        raise ValueError(
            f"Métricas de inferência ausentes: {', '.join(missing_infer)}"
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open(mode="r", newline="", encoding="utf-8") as file:
            existing_fields = next(csv.reader(file), [])
        if existing_fields != RESULT_FIELDS:
            raise ValueError(
                f"O esquema de '{csv_path}' não corresponde às colunas atuais de métricas. "
                "Use um novo arquivo CSV para não misturar esquemas diferentes."
            )

    row: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "dataset": dataset_name,
        "evaluation_split": evaluation_split,
        **{key: pred_metrics[key] for key in metric_fields},
        "train_time_sec": train_metrics["elapsed_time_sec"],
        "train_ram_peak_mb": train_metrics["ram_peak_mb"],
        "train_vram_peak_mb": train_metrics["vram_peak_mb"],
        "infer_time_1k_ms": infer_metrics["infer_time_1k_ms"],
        "infer_ram_peak_mb": infer_metrics["ram_peak_mb"],
        "infer_vram_peak_mb": infer_metrics["vram_peak_mb"],
    }

    with csv_path.open(mode="a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
