from pathlib import Path
from typing import Any

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

import config
from src.models.experiment_utils import save_best_hyperparameters

RANDOM_STATE = config.RANDOM_SEED
N_TRIALS = config.NUM_TRIALS


def build_xgb_model(
    params: dict[str, Any],
    random_state: int = RANDOM_STATE,
) -> XGBClassifier:
    """Cria um XGBoost novo com os hiperparâmetros fornecidos."""
    return XGBClassifier(
        **params,
        random_state=random_state,
        n_jobs=-1,
        eval_metric="logloss",
    )


def optimize_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = N_TRIALS,
    random_state: int = RANDOM_STATE,
    params_path: Path | None = None,
) -> dict[str, Any]:
    """Busca hiperparâmetros por AP e retorna apenas a melhor configuração."""
    if n_trials <= 0:
        raise ValueError("n_trials deve ser positivo.")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, 10.0
            ),
        }
        candidate = build_xgb_model(params, random_state=random_state)
        candidate.fit(X_train, y_train)
        val_probs = candidate.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, val_probs))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    if study.best_trial is None:
        raise RuntimeError("A otimização do XGBoost não produziu um trial válido.")

    best_params = dict(study.best_params)
    save_best_hyperparameters(
        best_params,
        "xgboost",
        float(study.best_value),
        n_trials,
        random_state,
        params_path,
    )
    return best_params


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    random_state: int = RANDOM_STATE,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> XGBClassifier:
    """Treina um XGBoost novo; pode incluir treino+validação no ajuste final."""
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val e y_val devem ser informados juntos.")

    if X_val is not None and y_val is not None:
        X_train = np.concatenate((X_train, X_val), axis=0)
        y_train = np.concatenate((y_train, y_val), axis=0)

    model = build_xgb_model(params, random_state=random_state)
    model.fit(X_train, y_train)
    return model
