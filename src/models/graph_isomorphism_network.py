from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

import config
import optuna
from sklearn.metrics import average_precision_score 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch_geometric.loader import DataLoader 
from torch_geometric.nn import GINEConv, global_add_pool
from torch_geometric.data import Data

from src.models.experiment_utils import create_optuna_pruner, save_best_hyperparameters
from src.utils.metrics import compute_predictive_metrics

RANDOM_STATE = config.RANDOM_SEED
N_TRIALS = config.NUM_TRIALS
MAX_EPOCHS = config.MAX_EPOCHS
EARLY_STOPPING_PATIENCE = config.EARLY_STOPPING_PATIENCE

class GINNet(nn.Module): 
    """Arquitetura da Graph Isomorphism Network (GIN) em PyTorch Geometric.""" 
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_layers: int,
        train_eps: bool,
        dropout_rate: float,
    ):
        super(GINNet, self).__init__() 
        self.convs = nn.ModuleList() 
        self.batch_norms = nn.ModuleList() 
        self.dropout_rate = dropout_rate 

        # Primeira camada convolucional com atributos das arestas
        mlp_initial = nn.Sequential( 
            nn.Linear(in_channels, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(), 
            nn.Linear(hidden_dim, hidden_dim), 
        ) 
        self.convs.append(
            GINEConv(mlp_initial, train_eps=train_eps, edge_dim=2)
        )
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim)) 

        # Camadas intermediárias 
        for _ in range(num_layers - 1): 
            mlp = nn.Sequential( 
                nn.Linear(hidden_dim, hidden_dim), 
                nn.BatchNorm1d(hidden_dim), 
                nn.ReLU(), 
                nn.Linear(hidden_dim, hidden_dim), 
            ) 
            self.convs.append(GINEConv(mlp, train_eps=train_eps, edge_dim=2))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim)) 

        # Cabeçote de classificação final (MLP pós-pooling) 
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2) 
        self.fc2 = nn.Linear(hidden_dim // 2, 1) 

    def forward(self, data): 
        x, edge_index, edge_attr, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )

        for conv, bn in zip(self.convs, self.batch_norms): 
            x = conv(x, edge_index, edge_attr)
            x = bn(x) 
            x = F.relu(x) 
            x = F.dropout(x, p=self.dropout_rate, training=self.training) 

        # Agregação global por soma (Readout / Global Pooling recomendado para GIN) 
        x = global_add_pool(x, batch) 

        # Camadas densas finais 
        x = F.relu(self.fc1(x)) 
        x = F.dropout(x, p=self.dropout_rate, training=self.training) 
        x = torch.sigmoid(self.fc2(x)) 
        
        return x.squeeze(-1)

def build_gin_model(
    in_channels: int,
    hidden_dim: int,
    num_layers: int,
    train_eps: bool,
    dropout_rate: float,
    random_state: int = RANDOM_STATE,
) -> GINNet:
    """Cria uma GIN nova com inicialização reproduzível."""

    torch.manual_seed(random_state)
    return GINNet(in_channels, hidden_dim, num_layers, train_eps, dropout_rate) 


def _validate_graphs(graphs: list[Data], split_name: str) -> None:
    if not graphs:
        raise ValueError(f"O conjunto {split_name} da GIN não contém grafos.")
    if any(graph.y is None or graph.y.numel() != 1 for graph in graphs):
        raise ValueError(f"Cada grafo em {split_name} deve ter um rótulo escalar.")
    labels = torch.tensor([int(graph.y.item()) for graph in graphs])
    if not torch.isin(labels, torch.tensor([0, 1])).all():
        raise ValueError(f"Os rótulos de {split_name} devem ser 0 ou 1.")


def _train_gin(
    graphs: list[Data],
    params: dict[str, Any],
    max_epochs: int,
    random_state: int,
    device: torch.device,
    val_graphs: list[Data] | None = None,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    trial: optuna.Trial | None = None,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[GINNet, int, float | None]:
    if max_epochs <= 0:
        raise ValueError("max_epochs deve ser positivo.")
    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience deve ser positivo.")
    _validate_graphs(graphs, "treino")
    in_channels = graphs[0].num_node_features
    if any(graph.num_node_features != in_channels for graph in graphs):
        raise ValueError("Todos os grafos devem ter a mesma quantidade de features.")
    if val_graphs is not None:
        _validate_graphs(val_graphs, "validação")
        if any(graph.num_node_features != in_channels for graph in val_graphs):
            raise ValueError("Treino e validação devem ter as mesmas features por nó.")

    generator = torch.Generator()
    generator.manual_seed(random_state)
    train_loader = DataLoader(
        graphs,
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    model = build_gin_model(
        in_channels,
        int(params["hidden_dim"]),
        int(params["num_layers"]),
        bool(params["train_eps"]),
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
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y.float())
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            batches_seen += 1

        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": epoch_loss / batches_seen,
        }

        if val_graphs is None:
            best_epoch = epoch
            if epoch_callback is not None:
                train_probabilities, train_targets = predict_gin(
                    model, graphs, batch_size=int(params["batch_size"])
                )
                epoch_record["training_metrics"] = compute_predictive_metrics(
                    train_targets, train_probabilities
                )
                epoch_record["elapsed_time_sec"] = perf_counter() - epoch_started
                epoch_callback(epoch_record)
            continue

        val_probs, val_targets = predict_gin(
            model, val_graphs, batch_size=int(params["batch_size"])
        )
        validation_ap = float(average_precision_score(val_targets, val_probs))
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


def optimize_gin(
    train_graphs: list[Data],
    val_graphs: list[Data],
    n_trials: int = N_TRIALS,
    max_epochs: int = MAX_EPOCHS,
    random_state: int = RANDOM_STATE,
    params_path: Path | None = None,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    use_median_pruner: bool | None = None,
    trial_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Executa a otimização de hiperparâmetros da GIN via Optuna focando na PR-AUC.
    Retorna apenas os hiperparâmetros do trial de melhor AP de validação.
    """
    if n_trials <= 0:
        raise ValueError("n_trials deve ser positivo.")
    if max_epochs <= 0:
        raise ValueError("max_epochs deve ser positivo.")
    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience deve ser positivo.")
    _validate_graphs(train_graphs, "treino")
    _validate_graphs(val_graphs, "validação")
    if any(graph.num_node_features != train_graphs[0].num_node_features for graph in val_graphs):
        raise ValueError("Treino e validação devem ter as mesmas features por nó.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def objective(trial: optuna.Trial) -> float:
        params = { 
            "num_layers": trial.suggest_int("num_layers", 2, 4),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "train_eps": trial.suggest_categorical("train_eps", [True, False]),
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
            _, best_epoch, best_score = _train_gin(
                train_graphs,
                params,
                max_epochs,
                random_state,
                device,
                val_graphs,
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
            raise RuntimeError("O treinamento da GIN não avaliou AP de validação.")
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
        raise RuntimeError("A otimização da GIN não produziu um trial válido.")

    best_params = dict(study.best_params)
    best_params["best_epoch"] = int(study.best_trial.user_attrs["best_epoch"])
    save_best_hyperparameters(
        best_params,
        "gin",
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


def train_gin(
    train_graphs: list[Data],
    params: dict[str, Any],
    max_epochs: int | None = None,
    random_state: int = RANDOM_STATE,
    val_graphs: list[Data] | None = None,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> GINNet:
    """Treina uma GIN nova; pode refazer o ajuste em treino+validação."""
    graphs = list(train_graphs)
    if val_graphs is not None:
        _validate_graphs(val_graphs, "validação")
        graphs.extend(val_graphs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_epochs = (
        max_epochs
        if max_epochs is not None
        else int(params.get("best_epoch", MAX_EPOCHS))
    )
    model, _, _ = _train_gin(
        graphs,
        params,
        selected_epochs,
        random_state,
        device,
        epoch_callback=epoch_callback,
    )
    return model


def predict_gin(
    model: GINNet,
    graphs: list[Data],
    batch_size: int = config.GIN_PREDICT_BATCH_SIZE,
) -> tuple[list[float], list[float]]:
    """Retorna probabilidades e rótulos na mesma ordem dos grafos recebidos."""
    if not graphs:
        raise ValueError("O conjunto de grafos para inferência está vazio.")
    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")

    device = next(model.parameters()).device
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    probabilities = []
    targets = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probabilities.extend(model(batch).cpu().tolist())
            targets.extend(batch.y.reshape(-1).cpu().tolist())

    return probabilities, targets
