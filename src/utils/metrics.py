import csv 
from pathlib import Path 
import numpy as np 
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score) 

def compute_predictive_metrics(y_true, y_prob, threshold=0.5): 
    """Calcula todas as métricas preditivas descritas no Capítulo 3 da monografia.""" 
    
    y_true = np.asarray(y_true) 
    y_prob = np.asarray(y_prob) 
    y_pred = (y_prob >= threshold).astype(int) 
    
    pr_auc = float(average_precision_score(y_true, y_prob)) 
    roc_auc = float(roc_auc_score(y_true, y_prob)) 
    mcc = float(matthews_corrcoef(y_true, y_pred)) 
    f1 = float(f1_score(y_true, y_pred, zero_division=0)) 
    precision = float(precision_score(y_true, y_pred, zero_division=0)) 
    recall = float(recall_score(y_true, y_pred, zero_division=0)) 
    return { 
        'pr_auc': pr_auc, 
        'roc_auc': roc_auc, 
        'mcc': mcc, 
        'f1_score': f1, 
        'precision': precision, 
        'recall': recall, 
    } 

def save_results_to_csv( 
    csv_path: Path, 
    model_name: str, 
    dataset_name: str, 
    pred_metrics: dict, 
    train_metrics: dict, 
    infer_metrics: dict, 
): 
    """Anexa os resultados de um experimento no arquivo CSV consolidado (append mode).""" 
    csv_path.parent.mkdir(parents=True, exist_ok=True) 
    file_exists = csv_path.exists() 
    fieldnames = [ 
        'model', 
        'dataset', 
        'pr_auc', 
        'roc_auc', 
        'mcc', 
        'f1_score', 
        'precision', 
        'recall', 
        'train_time_sec', 
        'train_ram_peak_mb', 
        'train_vram_peak_mb', 
        'infer_time_1k_ms', 
        'infer_ram_peak_mb', 
        'infer_vram_peak_mb', 
    ] 

    row = { 
        'model': model_name, 
        'dataset': dataset_name, 
        'pr_auc': pred_metrics['pr_auc'], 
        'roc_auc': pred_metrics['roc_auc'], 
        'mcc': pred_metrics['mcc'], 
        'f1_score': pred_metrics['f1_score'], 
        'precision': pred_metrics['precision'], 
        'recall': pred_metrics['recall'], 
        'train_time_sec': train_metrics['elapsed_time_sec'], 
        'train_ram_peak_mb': train_metrics['ram_peak_mb'], 
        'train_vram_peak_mb': train_metrics['vram_peak_mb'], 
        'infer_time_1k_ms': infer_metrics['infer_time_1k_ms'], 
        'infer_ram_peak_mb': infer_metrics['ram_peak_mb'], 
        'infer_vram_peak_mb': infer_metrics['vram_peak_mb'], 
    } 
    
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f: 
        writer = csv.DictWriter(f, fieldnames=fieldnames) 
        if not file_exists: 
            writer.writeheader() 
        writer.writerow(row)