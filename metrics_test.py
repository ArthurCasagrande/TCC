import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

df = pd.read_csv(
	r"/home/arthur/TCC/results/experiments/SARSCoV2_InVitro/gin/20261123T151745_797892Z/run_03/test_predictions.csv"
)
predicted_probability = df["predicted_probability"].to_numpy()
labels = df["true_label"].to_numpy()

print(predicted_probability)

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from skfp.metrics import enrichment_factor, bedroc_score

'''
from rdkit.ML.Scoring 
import Scoring

y_true = np.asarray(y_true)
scores = np.asarray(predicted_probability)
'''
# PR-AUC
precision, recall, _ = precision_recall_curve(labels, predicted_probability)
pr_auc = auc(recall, precision)

# Average Precision
ap = average_precision_score(labels, predicted_probability)

# ROC-AUC
roc_auc = roc_auc_score(labels, predicted_probability)
'''
# EF nos 10% melhores resultados
k = max(1, int(np.ceil(0.10 * len(labels))))
top_indices = np.argsort(predicted_probability)[::-1][:k]
ef_10 = (labels[top_indices].sum() / k) / (labels.sum() / len(labels))

# BEDROC (alpha = 20)
ranked_scores = sorted(
    zip(predicted_probability.tolist(), labels.tolist()),
    key=lambda item: item[0],
    reverse=True,
)
bedroc = Scoring.CalcBEDROC(ranked_scores, 1, 20.0)'''

ef = enrichment_factor(labels, predicted_probability, 0.10)

bedroc = bedroc_score(labels, predicted_probability, 20.0)

print(f"PR-AUC: {pr_auc:.4f}")
print(f"Average Precision: {ap:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"EF nos 10% melhores resultados: {ef:.4f}")
print(f"BEDROC (alpha = 20): {bedroc:.4f}")