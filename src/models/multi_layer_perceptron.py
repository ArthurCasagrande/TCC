from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np
import optuna
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

import config
from src.models.experiment_utils import create_optuna_pruner, save_best_hyperparameters
from src.utils.metrics import compute_predictive_metrics

RANDOM_STATE = config.RANDOM_SEED
N_TRIALS = config.NUM_TRIALS
MAX_EPOCHS = config.MAX_EPOCHS
EARLY_STOPPING_PATIENCE = config.EARLY_STOPPING_PATIENCE


class MLPNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout_rate: float,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim

        for _ in range(num_layers):
            layers.extend(
                (
                    nn.Linear(in_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                )
            )
            in_dim = hidden_dim

        layers.extend((nn.Linear(hidden_dim, 1), nn.Sigmoid()))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def build_mlp_model(
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout_rate: float,
    random_state: int = RANDOM_STATE,
) -> MLPNet:
    """Cria um MLP novo com inicialização reproduzível."""
    torch.manual_seed(random_state)
    return MLPNet(input_dim, hidden_dim, num_layers, dropout_rate)


def _validate_binary_split(y: np.ndarray, split_name: str) -> None:
    if y.ndim != 1:
        raise ValueError(f"{split_name} deve conter rótulos unidimensionais.")
    if y.size == 0:
        raise ValueError(f"{split_name} está vazio.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{split_name} deve conter apenas rótulos 0 e 1.")


def _train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    max_epochs: int,
    random_state: int,
    device: torch.device,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    trial: optuna.Trial | None = None,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[MLPNet, int, float | None]:
    if X_train.ndim != 2 or X_train.shape[0] != y_train.size:
        raise ValueError("X_train deve ser 2D e ter o mesmo número de linhas de y_train.")
    if X_train.shape[0] < 2:
        raise ValueError("O MLP requer pelo menos duas amostras para treinamento.")
    if max_epochs <= 0:
        raise ValueError("max_epochs deve ser positivo.")
    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience deve ser positivo.")
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val e y_val devem ser informados juntos.")
    if X_val is not None and y_val is not None:
        if X_val.ndim != 2 or X_val.shape[1] != X_train.shape[1]:
            raise ValueError("X_val deve ter a mesma quantidade de features que X_train.")
        if X_val.shape[0] != y_val.size:
            raise ValueError("X_val deve alinhar-se com y_val.")
        _validate_binary_split(y_val, "y_val")

    train_dataset = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    batch_size = int(params["batch_size"])
    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")
    if len(train_dataset) % batch_size == 1:
        batch_size = batch_size - 1 if batch_size > 2 else len(train_dataset)

    generator = torch.Generator()
    generator.manual_seed(random_state)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = build_mlp_model(
        X_train.shape[1],
        int(params["hidden_dim"]),
        int(params["num_layers"]),
        float(params["dropout"]),
        random_state=random_state,
    ).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )

    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        epoch_started = perf_counter()
        model.train()
        epoch_loss = 0.0
        batches_seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            batches_seen += 1

        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": epoch_loss / batches_seen,
        }

        if X_val is None or y_val is None:
            best_epoch = epoch
            if epoch_callback is not None:
                train_probabilities = predict_mlp(model, X_train)
                epoch_record["training_metrics"] = compute_predictive_metrics(
                    y_train, train_probabilities
                )
                epoch_record["elapsed_time_sec"] = perf_counter() - epoch_started
                epoch_callback(epoch_record)
            continue

        validation_ap = float(average_precision_score(y_val, predict_mlp(model, X_val)))
        epoch_record["validation_average_precision"] = validation_ap
        if epoch_callback is not None:
            epoch_record["elapsed_time_sec"] = perf_counter() - epoch_started
            epoch_callback(epoch_record)
        if trial is not None:
            trial.report(validation_ap, step=epoch)

        if validation_ap > best_score:
            best_score = validation_ap
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if trial is not None:
                trial.set_user_attr("best_epoch", best_epoch)
        else:
            epochs_without_improvement += 1

        if trial is not None and trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial podado na época {epoch}; AP de validação={validation_ap:.6f}."
            )
        if epochs_without_improvement >= early_stopping_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, (best_score if best_state is not None else None)


def optimize_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = N_TRIALS,
    max_epochs: int = MAX_EPOCHS,
    random_state: int = RANDOM_STATE,
    params_path: Path | None = None,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    use_median_pruner: bool | None = None,
    trial_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Busca hiperparâmetros por AP e retorna apenas a melhor configuração."""
    if n_trials <= 0:
        raise ValueError("n_trials deve ser positivo.")
    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)
    _validate_binary_split(y_train, "y_train")
    _validate_binary_split(y_val, "y_val")
    if X_train.ndim != 2 or X_train.shape[0] != y_train.size:
        raise ValueError("X_train deve ser 2D e alinhar-se com y_train.")
    if X_val.ndim != 2 or X_val.shape[0] != y_val.size:
        raise ValueError("X_val deve ser 2D e alinhar-se com y_val.")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("X_train e X_val devem ter a mesma quantidade de features.")
    if max_epochs <= 0:
        raise ValueError("max_epochs deve ser positivo.")
    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience deve ser positivo.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float(
                "weight_decay", 1e-6, 1e-3, log=True
            ),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
        if trial_callback is not None:
            trial_callback(
                {
                    "event": "trial_started",
                    "trial_number": trial.number,
                    "params": params,
                }
            )

        def log_epoch(record: Mapping[str, Any]) -> None:
            if trial_callback is not None:
                trial_callback(
                    {
                        "event": "trial_epoch",
                        "trial_number": trial.number,
                        **record,
                    }
                )

        try:
            _, best_epoch, best_score = _train_mlp(
                X_train,
                y_train,
                params,
                max_epochs,
                random_state,
                device,
                X_val,
                y_val,
                early_stopping_patience,
                trial,
                log_epoch if trial_callback is not None else None,
            )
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
        if best_score is None:
            raise RuntimeError("O treinamento do MLP não avaliou AP de validação.")
        trial.set_user_attr("best_epoch", best_epoch)
        return best_score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = create_optuna_pruner(use_median_pruner)
    study = optuna.create_study(
        direction="maximize", sampler=sampler, pruner=pruner
    )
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
    completed_trials = study.get_trials(
        deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
    )
    if not completed_trials:
        raise RuntimeError("A otimização do MLP não produziu um trial válido.")

    best_params = dict(study.best_params)
    best_params["best_epoch"] = int(study.best_trial.user_attrs["best_epoch"])
    save_best_hyperparameters(
        best_params,
        "mlp",
        float(study.best_value),
        n_trials,
        random_state,
        params_path,
        max_epochs=max_epochs,
        training_metadata={
            "early_stopping_patience": early_stopping_patience,
            "best_epoch": best_params["best_epoch"],
            "median_pruner_enabled": use_median_pruner
            if use_median_pruner is not None
            else config.OPTUNA_MEDIAN_PRUNER_ENABLED,
            "median_pruner_warmup_epochs": config.OPTUNA_MEDIAN_PRUNER_WARMUP_EPOCHS,
            "median_pruner_startup_trials": config.OPTUNA_MEDIAN_PRUNER_STARTUP_TRIALS,
        },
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


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    max_epochs: int | None = None,
    random_state: int = RANDOM_STATE,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> MLPNet:
    """Treina um MLP novo; pode refazer o ajuste em treino+validação."""
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    _validate_binary_split(y_train, "y_train")

    if (X_val is None) != (y_val is None):
        raise ValueError("X_val e y_val devem ser informados juntos.")
    if X_val is not None and y_val is not None:
        X_val = np.asarray(X_val)
        y_val = np.asarray(y_val)
        _validate_binary_split(y_val, "y_val")
        if X_val.ndim != 2 or X_val.shape[1] != X_train.shape[1]:
            raise ValueError("X_val deve ter a mesma quantidade de features que X_train.")
        if X_val.shape[0] != y_val.size:
            raise ValueError("X_val deve alinhar-se com y_val.")
        X_train = np.concatenate((X_train, X_val), axis=0)
        y_train = np.concatenate((y_train, y_val), axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_epochs = (
        max_epochs
        if max_epochs is not None
        else int(params.get("best_epoch", MAX_EPOCHS))
    )
    model, _, _ = _train_mlp(
        X_train,
        y_train,
        params,
        selected_epochs,
        random_state,
        device,
        epoch_callback=epoch_callback,
    )
    return model


def predict_mlp(
    model: MLPNet,
    X: np.ndarray,
    batch_size: int = config.MLP_PREDICT_BATCH_SIZE,
) -> np.ndarray:
    """Gera probabilidades de classe positiva em lotes e na ordem de entrada."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X deve ser uma matriz bidimensional.")
    if X.shape[0] == 0:
        raise ValueError("X não pode estar vazio.")
    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")

    device = next(model.parameters()).device
    loader = DataLoader(
        torch.as_tensor(X, dtype=torch.float32),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    probabilities = []
    with torch.no_grad():
        for batch in loader:
            probabilities.extend(model(batch.to(device)).cpu().tolist())
    return np.asarray(probabilities)
