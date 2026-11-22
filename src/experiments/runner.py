import argparse
import importlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import config
from src.data.loader import load_data
from src.utils.metrics import compute_predictive_metrics
from src.utils.profiling import ResourceProfiler

METRIC_KEYS = (
    "average_precision",
    "ef",
    "bedroc",
    "roc_auc",
    "pr_auc",
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_trained_model(
    model: Any,
    model_name: str,
    dataset_name: str,
    seed: int,
    params: dict[str, Any],
    path: Path,
    input_dim: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if model_name == "xgb":
        model.save_model(path)
        return

    model_config: dict[str, Any] = {
        "hidden_dim": int(params["hidden_dim"]),
        "num_layers": int(params["num_layers"]),
        "dropout_rate": float(params["dropout"]),
    }
    if model_name == "mlp":
        if input_dim is None:
            raise ValueError("input_dim é necessário para salvar o MLP.")
        model_config["input_dim"] = input_dim
    elif model_name == "gin":
        model_config.update(
            {
                "in_channels": model.convs[0].nn[0].in_features,
                "train_eps": bool(params["train_eps"]),
            }
        )

    torch.save(
        {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "seed": seed,
            "params": params,
            "model_config": model_config,
            "state_dict": model.state_dict(),
        },
        path,
    )


def _load_splits(
    dataset_name: str, model_type: str
) -> tuple[Any, Any, Any, Any, Any, Any]:
    loaded = load_data(dataset_name, model_type)
    if model_type == "classical":
        return loaded
    if model_type == "graph":
        train_graphs, val_graphs, test_graphs = loaded
        y_train = np.asarray([float(graph.y.item()) for graph in train_graphs])
        y_val = np.asarray([float(graph.y.item()) for graph in val_graphs])
        y_test = np.asarray([float(graph.y.item()) for graph in test_graphs])
        return train_graphs, y_train, val_graphs, y_val, test_graphs, y_test
    raise ValueError(f"Tipo de dados não suportado: {model_type}")


def _run_single(
    model_name: str,
    dataset_name: str,
    run_number: int,
    seed: int,
    output_dir: Path,
    n_trials: int,
    max_epochs: int,
    use_median_pruner: bool | None,
) -> dict[str, Any]:
    model_type, module_path, optimize_name = config.MODELS[model_name]
    model_module = importlib.import_module(module_path)
    optimize_fn = getattr(model_module, optimize_name)
    train_fn = getattr(model_module, f"train_{model_name}")

    X_train, y_train, X_val, y_val, X_test, y_test = _load_splits(
        dataset_name, model_type
    )
    run_dir = output_dir / f"run_{run_number:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    params_path = run_dir / "best_hyperparameters.json"
    model_extension = ".json" if model_name == "xgb" else ".pt"
    model_path = run_dir / f"trained_model{model_extension}"

    _seed_everything(seed)
    profiler = ResourceProfiler()

    print(f"\n[{model_name.upper()} | {dataset_name} | execução {run_number}]")
    print(f"Seed: {seed}")

    profiler.start()
    if model_name == "xgb":
        best_params = optimize_fn(
            X_train,
            y_train,
            X_val,
            y_val,
            n_trials=n_trials,
            random_state=seed,
            params_path=params_path,
        )
    elif model_name == "gin":
        best_params = optimize_fn(
            X_train,
            X_val,
            n_trials=n_trials,
            max_epochs=max_epochs,
            random_state=seed,
            params_path=params_path,
            use_median_pruner=use_median_pruner,
        )
    else:
        best_params = optimize_fn(
            X_train,
            y_train,
            X_val,
            y_val,
            n_trials=n_trials,
            max_epochs=max_epochs,
            random_state=seed,
            params_path=params_path,
            use_median_pruner=use_median_pruner,
        )
    optimization_metrics = profiler.stop()
    print(f"Melhores hiperparâmetros: {best_params}")
    print(f"Busca Optuna: {optimization_metrics}")
    print(f"Hiperparâmetros salvos em: {params_path}")

    profiler.start()
    if model_name == "xgb":
        model = train_fn(
            X_train,
            y_train,
            best_params,
            random_state=seed,
            X_val=X_val,
            y_val=y_val,
        )
    elif model_name == "mlp":
        model = train_fn(
            X_train,
            y_train,
            best_params,
            random_state=seed,
            X_val=X_val,
            y_val=y_val,
        )
    else:
        model = train_fn(
            X_train,
            best_params,
            random_state=seed,
            val_graphs=X_val,
        )
    _save_trained_model(
        model,
        model_name,
        dataset_name,
        seed,
        best_params,
        model_path,
        input_dim=X_train.shape[1] if model_name == "mlp" else None,
    )
    training_metrics = profiler.stop()
    print(f"Treino final e salvamento: {training_metrics}")
    print(f"Modelo salvo em: {model_path}")

    profiler.start()
    if model_name == "xgb":
        class_one_index = np.flatnonzero(model.classes_ == 1)
        if class_one_index.size != 1:
            raise ValueError("XGBoost não encontrou uma única classe positiva (1).")
        probabilities = model.predict_proba(X_test)[:, int(class_one_index[0])]
    elif model_name == "mlp":
        probabilities = model_module.predict_mlp(model, X_test)
    else:
        probabilities, graph_test_labels = model_module.predict_gin(model, X_test)
        if not np.array_equal(np.asarray(graph_test_labels), y_test):
            raise RuntimeError("Os rótulos retornados pela GIN não alinham com y_test.")
    inference_metrics = profiler.stop(n_samples=len(y_test))
    print(f"Inferência: {inference_metrics}")

    predictive_metrics = compute_predictive_metrics(y_test, probabilities)
    print("Métricas no conjunto de teste:")
    for metric_name in METRIC_KEYS:
        print(f"  {metric_name}: {predictive_metrics[metric_name]:.6f}")

    return {
        "run": run_number,
        "seed": seed,
        "best_params": best_params,
        "optimization_resources": optimization_metrics,
        "training_resources": training_metrics,
        "inference_resources": inference_metrics,
        "metrics": predictive_metrics,
        "model_path": model_path,
        "hyperparameters_path": params_path,
    }


def run_experiment(
    model_name: str,
    dataset_name: str,
    runs: int = config.EXPERIMENT_REPEATS,
    n_trials: int = config.NUM_TRIALS,
    max_epochs: int = config.MAX_EPOCHS,
    random_state: int = config.RANDOM_SEED,
    use_median_pruner: bool | None = None,
    output_root: Path = config.EXPERIMENTS_DIR,
) -> dict[str, Any]:
    """Executa repetições completas de otimização, treino, teste e avaliação."""
    if model_name not in config.MODELS:
        raise ValueError(f"Modelo não suportado: {model_name}")
    if dataset_name not in config.DATASETS:
        raise ValueError(f"Dataset não suportado: {dataset_name}")
    if runs <= 0 or n_trials <= 0 or max_epochs <= 0:
        raise ValueError("runs, n_trials e max_epochs devem ser positivos.")
    if model_name == "xgb" and use_median_pruner:
        raise ValueError("MedianPruner está disponível apenas para MLP e GIN.")

    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    experiment_dir = output_root / dataset_name / model_name / experiment_id
    results = []

    print("=" * 72)
    print(f"Experimento: modelo={model_name} | dataset={dataset_name}")
    print(f"Repetições={runs} | trials por repetição={n_trials}")
    if model_name != "xgb":
        print(
            "Limite de épocas="
            f"{max_epochs} | paciência={config.EARLY_STOPPING_PATIENCE} | "
            f"MedianPruner={config.OPTUNA_MEDIAN_PRUNER_ENABLED if use_median_pruner is None else use_median_pruner}"
        )
    print(f"Saídas: {experiment_dir}")
    print("=" * 72)

    for run_number in range(1, runs + 1):
        seed = random_state + run_number - 1
        results.append(
            _run_single(
                model_name,
                dataset_name,
                run_number,
                seed,
                experiment_dir,
                n_trials,
                max_epochs,
                use_median_pruner,
            )
        )

    means = {
        metric_name: float(np.mean([result["metrics"][metric_name] for result in results]))
        for metric_name in METRIC_KEYS
    }
    print("\n" + "=" * 72)
    print(f"Resumo: {model_name.upper()} | {dataset_name}")
    for result in results:
        metrics = result["metrics"]
        values = " | ".join(
            f"{name}={metrics[name]:.6f}" for name in METRIC_KEYS
        )
        print(f"Execução {result['run']} (seed={result['seed']}): {values}")
    print("Média das execuções:")
    for metric_name, mean_value in means.items():
        print(f"  {metric_name}: {mean_value:.6f}")
    print("=" * 72)

    return {
        "experiment_id": experiment_id,
        "model": model_name,
        "dataset": dataset_name,
        "runs": results,
        "mean_metrics": means,
        "output_dir": experiment_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa um experimento completo para um modelo e dataset."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=tuple(config.MODELS),
        help="Modelo a executar.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=config.DATASETS,
        help="Dataset a utilizar.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=config.EXPERIMENT_REPEATS,
        help="Número de repetições completas (padrão: 3).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=config.NUM_TRIALS,
        help="Trials Optuna por repetição.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=config.MAX_EPOCHS,
        help="Limite de épocas por trial de MLP/GIN.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Seed inicial; cada repetição incrementa este valor.",
    )
    parser.add_argument(
        "--median-pruner",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ativa/desativa MedianPruner para MLP/GIN (padrão: config.py).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.EXPERIMENTS_DIR,
        help="Diretório raiz para modelos e hiperparâmetros salvos.",
    )
    args = parser.parse_args()

    run_experiment(
        model_name=args.model,
        dataset_name=args.dataset,
        runs=args.runs,
        n_trials=args.trials,
        max_epochs=args.max_epochs,
        random_state=args.seed,
        use_median_pruner=args.median_pruner,
        output_root=args.output_dir,
    )


if __name__ == "__main__":
    main()
