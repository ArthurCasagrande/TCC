import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna

import config


def save_best_hyperparameters(
    params: dict[str, Any],
    model_name: str,
    best_score: float,
    n_trials: int,
    random_state: int,
    params_path: Path | None,
    max_epochs: int | None = None,
    training_metadata: dict[str, Any] | None = None,
) -> None:
    """Persists the winning Optuna configuration when an output path is supplied."""
    if params_path is None:
        return

    record: dict[str, Any] = {
        "model": model_name,
        "selection_metric": "average_precision",
        "best_validation_average_precision": best_score,
        "n_trials": n_trials,
        "random_state": random_state,
        "best_params": params,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if max_epochs is not None:
        record["max_epochs"] = max_epochs
    if training_metadata is not None:
        record["training_metadata"] = training_metadata

    params_path.parent.mkdir(parents=True, exist_ok=True)
    params_path.write_text(
        json.dumps(record, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def create_optuna_pruner(enabled: bool | None = None) -> optuna.pruners.BasePruner:
    """Cria o MedianPruner configurado ou um pruner inerte para comparação."""
    if enabled is None:
        enabled = config.OPTUNA_MEDIAN_PRUNER_ENABLED
    if not enabled:
        return optuna.pruners.NopPruner()

    warmup_epochs = config.OPTUNA_MEDIAN_PRUNER_WARMUP_EPOCHS
    startup_trials = config.OPTUNA_MEDIAN_PRUNER_STARTUP_TRIALS
    if warmup_epochs < 0:
        raise ValueError("OPTUNA_MEDIAN_PRUNER_WARMUP_EPOCHS não pode ser negativo.")
    if startup_trials < 0:
        raise ValueError("OPTUNA_MEDIAN_PRUNER_STARTUP_TRIALS não pode ser negativo.")

    return optuna.pruners.MedianPruner(
        n_startup_trials=startup_trials,
        n_warmup_steps=warmup_epochs,
        interval_steps=1,
    )
