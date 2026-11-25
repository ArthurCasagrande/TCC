from pathlib import Path
from typing import Any, Callable, Mapping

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
    trial_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Busca hiperparâmetros por AP e retorna apenas a melhor configuração."""
    if n_trials <= 0:
        raise ValueError("n_trials deve ser positivo.")

    ratio = np.sum(y_train == 0) / np.sum(y_train == 1)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 800, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 8
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", 1, 10
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.5, 1.0
            ),
            "gamma": trial.suggest_float(
                "gamma", 0.0, 5.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 0.0, 5.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.01, 100.0, log=True
            ),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, float(ratio), log=True
            ),
            "objective": "binary:logistic",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": 4,
        }
        
        if trial_callback is not None:
            trial_callback(
                {
                    "event": "trial_started",
                    "trial_number": trial.number,
                    "params": params,
                }
            )
        try:
            candidate = build_xgb_model(params, random_state=random_state)
            candidate.fit(X_train, y_train)
            val_probs = candidate.predict_proba(X_val)[:, 1]
            return float(average_precision_score(y_val, val_probs))
        except Exception as error:
            if trial_callback is not None:
                trial_callback(
                    {
                        "event": "trial_failed",
                        "trial_number": trial.number,
                        "params": params,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            raise

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def log_trial_finished(
        finished_study: optuna.Study, finished_trial: optuna.trial.FrozenTrial
    ) -> None:
        if trial_callback is not None:
            trial_callback(
                {
                    "event": "trial_finished",
                    "trial_number": finished_trial.number,
                    "state": finished_trial.state.name,
                    "params": finished_trial.params,
                    "value": finished_trial.value,
                    "duration_sec": (
                        finished_trial.duration.total_seconds()
                        if finished_trial.duration is not None
                        else None
                    ),
                    "intermediate_values": finished_trial.intermediate_values,
                    "user_attrs": finished_trial.user_attrs,
                }
            )

    study.optimize(
        objective,
        n_trials=n_trials,
        callbacks=[log_trial_finished] if trial_callback is not None else None,
    )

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
    if trial_callback is not None:
        trial_callback(
            {
                "event": "optimization_completed",
                "best_trial_number": study.best_trial.number,
                "best_validation_average_precision": float(study.best_value),
                "best_params": best_params,
                "n_trials": n_trials,
            }
        )
    return best_params


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    random_state: int = RANDOM_STATE,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> XGBClassifier:
    """Treina um XGBoost novo; pode incluir treino+validação no ajuste final."""
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val e y_val devem ser informados juntos.")

    if X_val is not None and y_val is not None:
        X_train = np.concatenate((X_train, X_val), axis=0)
        y_train = np.concatenate((y_train, y_val), axis=0)

    model = build_xgb_model(params, random_state=random_state)
    if epoch_callback is None:
        model.fit(X_train, y_train)
    else:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train)],
            verbose=False,
        )
        history = model.evals_result()
        train_logloss = history["validation_0"]["logloss"]
        for boosting_round, loss in enumerate(train_logloss, start=1):
            epoch_callback(
                {
                    "epoch": boosting_round,
                    "boosting_round": boosting_round,
                    "train_logloss": float(loss),
                }
            )
    return model
