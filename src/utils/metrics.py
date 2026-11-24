import config
from typing import Any

import numpy as np
from skfp.metrics import bedroc_score, enrichment_factor
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

def compute_predictive_metrics(
    y_true: Any,
    y_prob: Any,
    ef_fraction: float = config.EF_FRACTION,
    bedroc_alpha: float = config.BEDROC_ALPHA,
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
    if not 0 < ef_fraction < 1:
        raise ValueError("ef_fraction deve estar no intervalo (0, 1).")
    if not np.isfinite(bedroc_alpha) or bedroc_alpha <= 0:
        raise ValueError("bedroc_alpha deve ser um valor finito positivo.")
    if bedroc_alpha > 700:
        raise ValueError("bedroc_alpha deve ser menor ou igual a 700.")
    if np.unique(labels).size != 2:
        raise ValueError("As métricas ROC-AUC e BEDROC requerem as duas classes.")

    labels = labels.astype(np.int8, copy=False)
    precision, recall, _ = precision_recall_curve(labels, probabilities)

    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "ef": float(enrichment_factor(labels, probabilities, ef_fraction)),
        "ef_fraction": float(ef_fraction),
        "bedroc": float(bedroc_score(labels, probabilities, float(bedroc_alpha))),
        "bedroc_alpha": float(bedroc_alpha),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(auc(recall, precision)),
    }
