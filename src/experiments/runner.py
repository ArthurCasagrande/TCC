import argparse
import csv
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
import platform
import random
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd
import psutil
import torch

import config
from src.analysis.experiment_report import generate_experiment_sources
from src.data.loader import load_data
from src.experiments.experiment_logging import (
    JsonlEventLogger,
    write_json,
)
from src.utils.metrics import compute_predictive_metrics
from src.utils.profiling import ResourceProfiler

METRIC_KEYS = (
    "average_precision",
    "ef",
    "bedroc",
    "roc_auc",
    "pr_auc",
)


class _TeeStream:
    def __init__(self, console: TextIO, log_file: TextIO):
        self._console = console
        self._log_file = log_file

    def write(self, text: str) -> int:
        written = self._console.write(text)
        self._log_file.write(text)
        self._log_file.flush()
        return written

    def flush(self) -> None:
        self._console.flush()
        self._log_file.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._console, name)


@contextmanager
def _capture_terminal_output(log_path: Path) -> Iterator[None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with log_path.open(
        "w",
        encoding="utf-8",
        errors="backslashreplace",
    ) as log_file:
        tee_stdout = _TeeStream(original_stdout, log_file)
        tee_stderr = _TeeStream(original_stderr, log_file)
        logger_handlers: list[tuple[logging.StreamHandler, TextIO]] = []
        try:
            seen_handlers = set()
            loggers = [logging.getLogger()]
            loggers.extend(
                logger
                for logger in logging.root.manager.loggerDict.values()
                if isinstance(logger, logging.Logger)
            )
            for logger in loggers:
                for handler in logger.handlers:
                    if id(handler) in seen_handlers or not isinstance(
                        handler, logging.StreamHandler
                    ):
                        continue
                    seen_handlers.add(id(handler))
                    stream_property = getattr(type(handler), "stream", None)
                    if isinstance(
                        stream_property, property
                    ) and stream_property.fset is None:
                        continue
                    if handler.stream is original_stdout:
                        replacement = tee_stdout
                    elif handler.stream is original_stderr:
                        replacement = tee_stderr
                    else:
                        continue
                    logger_handlers.append((handler, handler.stream))
                    handler.setStream(replacement)

            sys.stdout = tee_stdout
            sys.stderr = tee_stderr
            yield
        except BaseException:
            traceback.print_exc(file=log_file)
            log_file.flush()
            raise
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            for handler, original_stream in logger_handlers:
                handler.setStream(original_stream)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _hardware_snapshot() -> dict[str, Any]:
    package_names = (
        "numpy",
        "optuna",
        "psutil",
        "rdkit",
        "scikit-learn",
        "torch",
        "torch-geometric",
        "xgboost",
    )
    packages = {}
    for package_name in package_names:
        try:
            packages[package_name] = version(package_name)
        except PackageNotFoundError:
            packages[package_name] = None

    cuda_available = torch.cuda.is_available()
    cuda_arch_list = torch.cuda.get_arch_list() if cuda_available else []
    gpus = []
    if cuda_available:
        for device_index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(device_index)
            architecture = f"sm_{properties.major}{properties.minor}"
            gpus.append(
                {
                    "index": device_index,
                    "name": properties.name,
                    "compute_capability": [properties.major, properties.minor],
                    "torch_kernel_architecture_supported": (
                        architecture in cuda_arch_list
                    ),
                    "total_memory_bytes": properties.total_memory,
                }
            )

    memory = psutil.virtual_memory()
    try:
        cudnn_version = torch.backends.cudnn.version()
        cudnn_version_error = None
    except RuntimeError as error:
        cudnn_version = None
        cudnn_version_error = str(error)

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "system": {
            "platform": platform.platform(),
            "operating_system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "cpu_logical_count": psutil.cpu_count(logical=True),
            "cpu_physical_count": psutil.cpu_count(logical=False),
            "ram_total_bytes": memory.total,
        },
        "software": {
            "packages": packages,
            "torch_cuda_version": torch.version.cuda,
            "torch_cuda_arch_list": cuda_arch_list,
            "cudnn_version": cudnn_version,
            "cudnn_version_error": cudnn_version_error,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
        "runtime_environment": {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "gpus": gpus,
    }


def _mean_numeric_fields(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    common_keys = set.intersection(*(set(record) for record in records))
    means = {}
    for key in sorted(common_keys):
        values = [record[key] for record in records]
        if all(
            isinstance(value, (int, float, np.number))
            and not isinstance(value, bool)
            and np.isfinite(value)
            for value in values
        ):
            means[key] = float(np.mean(values))
    return means


def _record_phase_failure(
    logger: JsonlEventLogger, profiler: ResourceProfiler, error: Exception
) -> None:
    try:
        resources = profiler.stop()
        profiling_error = None
    except Exception as stop_error:
        resources = None
        profiling_error = {
            "error_type": type(stop_error).__name__,
            "error": str(stop_error),
        }
    logger.log(
        "phase_failed",
        error_type=type(error).__name__,
        error=str(error),
        resources=resources,
        profiling_error=profiling_error,
    )


def _positive_class_probabilities(
    model_name: str,
    model: Any,
    model_module: Any,
    features: Any,
    expected_labels: np.ndarray,
) -> np.ndarray:
    if model_name == "xgb":
        class_one_index = np.flatnonzero(model.classes_ == 1)
        if class_one_index.size != 1:
            raise ValueError("XGBoost não encontrou uma única classe positiva (1).")
        return model.predict_proba(features)[:, int(class_one_index[0])]
    if model_name == "mlp":
        return model_module.predict_mlp(model, features)

    probabilities, graph_labels = model_module.predict_gin(model, features)
    if not np.array_equal(np.asarray(graph_labels), expected_labels):
        raise RuntimeError("Os rótulos retornados pela GIN não alinham com os esperados.")
    return np.asarray(probabilities)


def _load_test_molecule_metadata(
    dataset_name: str, model_type: str, expected_labels: np.ndarray
) -> list[dict[str, Any]]:
    metadata_path = (
        config.DATA_PROCESSED
        / dataset_name
        / model_type
        / "test_metadata.csv"
    )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadados das moléculas de teste não encontrados: {metadata_path}. "
            "Execute novamente a featurização para gerar os IDs alinhados "
            "às features."
        )

    frame = pd.read_csv(metadata_path, dtype={"drug_id": "string"})
    required_columns = {
        "source_row_index",
        "drug_id",
        "smiles",
        "true_label",
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{metadata_path} não contém as colunas obrigatórias: "
            f"{', '.join(sorted(missing_columns))}"
        )

    source_row_indices = pd.to_numeric(
        frame["source_row_index"], errors="coerce"
    )
    labels = pd.to_numeric(frame["true_label"], errors="coerce")
    drug_ids = frame["drug_id"]
    smiles = frame["smiles"]
    if (
        source_row_indices.isna().any()
        or not np.equal(
            source_row_indices,
            np.floor(source_row_indices),
        ).all()
        or source_row_indices.duplicated().any()
    ):
        raise ValueError(
            f"Índices de origem inválidos em {metadata_path}."
        )
    if (
        drug_ids.isna().any()
        or drug_ids.str.strip().eq("").any()
        or drug_ids.duplicated().any()
    ):
        raise ValueError(
            f"Drug_ID ausente ou duplicado em {metadata_path}."
        )
    if (
        labels.isna().any()
        or not labels.isin((0, 1)).all()
        or smiles.isna().any()
        or smiles.astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            f"SMILES ou rótulos inválidos em {metadata_path}."
        )
    labels = labels.to_numpy(dtype=np.int64)
    if not np.array_equal(labels, expected_labels):
        raise RuntimeError(
            "Os rótulos ou a ordem dos metadados de teste não alinham com os "
            "exemplos carregados para inferência. Refaça a featurização."
        )
    return [
        {
            "source_row_index": int(source_row_index),
            "drug_id": str(drug_id),
            "smiles": str(molecule_smiles),
            "true_label": int(label),
        }
        for source_row_index, drug_id, molecule_smiles, label in zip(
            source_row_indices,
            drug_ids,
            smiles,
            labels,
        )
    ]


def _save_test_predictions(
    path: Path,
    molecules: list[dict[str, Any]],
    probabilities: np.ndarray,
) -> None:
    if len(molecules) != probabilities.size:
        raise ValueError(
            "A quantidade de probabilidades não corresponde às moléculas de teste."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "record_index",
        "drug_id",
        "smiles",
        "true_label",
        "predicted_probability",
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for molecule, probability in zip(molecules, probabilities):
            writer.writerow(
                {
                    "record_index": molecule["source_row_index"],
                    "drug_id": molecule["drug_id"],
                    "smiles": molecule["smiles"],
                    "true_label": molecule["true_label"],
                    "predicted_probability": float(probability),
                }
            )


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
    test_molecules = _load_test_molecule_metadata(
        dataset_name, model_type, y_test
    )
    run_dir = output_dir / f"run_{run_number:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    params_path = run_dir / "best_hyperparameters.json"
    model_extension = ".json" if model_name == "xgb" else ".pt"
    model_path = run_dir / f"trained_model{model_extension}"
    test_predictions_path = run_dir / "test_predictions.csv"
    log_context = {
        "model": model_name,
        "dataset": dataset_name,
        "run": run_number,
        "seed": seed,
    }
    optimization_log = JsonlEventLogger(
        run_dir / "optimization.jsonl", log_context
    )
    training_log = JsonlEventLogger(run_dir / "training.jsonl", log_context)
    inference_log = JsonlEventLogger(run_dir / "inference.jsonl", log_context)

    _seed_everything(seed)
    profiler = ResourceProfiler()

    print(f"\n[{model_name.upper()} | {dataset_name} | execução {run_number}]")
    print(f"Seed: {seed}")

    optimization_log.log(
        "phase_started",
        n_trials=n_trials,
        max_epochs=max_epochs if model_name != "xgb" else None,
        training_molecules=len(y_train),
        validation_molecules=len(y_val),
        use_median_pruner=(
            config.OPTUNA_MEDIAN_PRUNER_ENABLED
            if use_median_pruner is None
            else use_median_pruner
        ),
    )
    try:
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
                trial_callback=optimization_log.log_record,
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
                trial_callback=optimization_log.log_record,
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
                trial_callback=optimization_log.log_record,
            )
        optimization_metrics = profiler.stop()
    except Exception as error:
        _record_phase_failure(optimization_log, profiler, error)
        raise
    hyperparameter_record = json.loads(params_path.read_text(encoding="utf-8"))
    best_validation_ap = float(
        hyperparameter_record["best_validation_average_precision"]
    )
    optimization_summary = {
        "best_validation_average_precision": best_validation_ap,
        **optimization_metrics,
    }
    optimization_log.log(
        "phase_finished",
        best_params=best_params,
        best_validation_average_precision=best_validation_ap,
        resources=optimization_metrics,
        hyperparameters_path=params_path,
    )
    print(f"Melhores hiperparâmetros: {best_params}")
    print(f"Busca Optuna: {optimization_metrics}")
    print(f"Hiperparâmetros salvos em: {params_path}")

    if model_type == "classical":
        training_features = np.concatenate((X_train, X_val), axis=0)
        training_labels = np.concatenate((y_train, y_val), axis=0)
    else:
        training_features = list(X_train) + list(X_val)
        training_labels = np.concatenate((y_train, y_val), axis=0)

    training_log.log(
        "phase_started",
        best_params=best_params,
        training_molecules=len(training_labels),
        metric_source="training_data",
    )

    def log_training_epoch(record: dict[str, Any]) -> None:
        training_log.log("epoch_metrics", **record)

    try:
        profiler.start()
        if model_name == "xgb":
            model = train_fn(
                X_train,
                y_train,
                best_params,
                random_state=seed,
                X_val=X_val,
                y_val=y_val,
                epoch_callback=log_training_epoch,
            )
        elif model_name == "mlp":
            model = train_fn(
                X_train,
                y_train,
                best_params,
                random_state=seed,
                X_val=X_val,
                y_val=y_val,
                epoch_callback=log_training_epoch,
            )
        else:
            model = train_fn(
                X_train,
                best_params,
                random_state=seed,
                val_graphs=X_val,
                epoch_callback=log_training_epoch,
            )
        training_probabilities = _positive_class_probabilities(
            model_name,
            model,
            model_module,
            training_features,
            training_labels,
        )
        training_predictive_metrics = compute_predictive_metrics(
            training_labels, training_probabilities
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
    except Exception as error:
        _record_phase_failure(training_log, profiler, error)
        raise
    training_summary = {
        "metrics": training_predictive_metrics,
        "resources": training_metrics,
    }
    training_log.log(
        "phase_finished",
        metrics=training_predictive_metrics,
        resources=training_metrics,
        model_path=model_path,
    )
    print(f"Treino final e salvamento: {training_metrics}")
    print(f"Modelo salvo em: {model_path}")

    inference_log.log(
        "phase_started",
        evaluation_split="test",
        test_molecules=len(y_test),
        predictions_path=test_predictions_path,
    )
    try:
        profiler.start()
        probabilities = _positive_class_probabilities(
            model_name, model, model_module, X_test, y_test
        )
        inference_metrics = profiler.stop(n_samples=len(y_test))
    except Exception as error:
        _record_phase_failure(inference_log, profiler, error)
        raise
    try:
        predictive_metrics = compute_predictive_metrics(y_test, probabilities)
        _save_test_predictions(
            test_predictions_path,
            test_molecules,
            probabilities,
        )
    except Exception as error:
        inference_log.log(
            "phase_failed",
            error_type=type(error).__name__,
            error=str(error),
            resources=inference_metrics,
            profiling_error=None,
        )
        raise
    print(f"Inferência: {inference_metrics}")

    inference_summary = {
        "metrics": predictive_metrics,
        "resources": inference_metrics,
    }
    inference_log.log(
        "phase_finished",
        evaluation_split="test",
        metrics=predictive_metrics,
        resources=inference_metrics,
        test_molecules=len(y_test),
        predictions_path=test_predictions_path,
    )
    print("Métricas no conjunto de teste:")
    for metric_name in METRIC_KEYS:
        print(f"  {metric_name}: {predictive_metrics[metric_name]:.6f}")

    return {
        "run": run_number,
        "seed": seed,
        "best_params": best_params,
        "optimization": optimization_summary,
        "training": training_summary,
        "inference": inference_summary,
        "metrics": predictive_metrics,
        "model_path": model_path,
        "hyperparameters_path": params_path,
        "test_predictions_path": test_predictions_path,
        "log_paths": {
            "optimization": optimization_log.path,
            "training": training_log.path,
            "inference": inference_log.path,
        },
    }


def _run_experiment(
    model_name: str,
    dataset_name: str,
    runs: int,
    n_trials: int,
    max_epochs: int,
    random_state: int,
    use_median_pruner: bool | None,
    output_root: Path,
    experiment_id: str,
) -> dict[str, Any]:
    """Executa repetições completas de otimização, treino, teste e avaliação."""
    experiment_dir = output_root / dataset_name / model_name / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)
    hardware = _hardware_snapshot()
    write_json(experiment_dir / "hardware.json", hardware)
    experiment_config = {
        "experiment_id": experiment_id,
        "model": model_name,
        "dataset": dataset_name,
        "runs": runs,
        "trials_per_run": n_trials,
        "max_epochs": max_epochs if model_name != "xgb" else None,
        "random_seed_base": random_state,
        "median_pruner_enabled": (
            config.OPTUNA_MEDIAN_PRUNER_ENABLED
            if use_median_pruner is None
            else use_median_pruner
        ),
        "early_stopping_patience": (
            config.EARLY_STOPPING_PATIENCE if model_name != "xgb" else None
        ),
        "median_pruner_warmup_epochs": (
            config.OPTUNA_MEDIAN_PRUNER_WARMUP_EPOCHS
            if model_name != "xgb"
            else None
        ),
        "median_pruner_startup_trials": (
            config.OPTUNA_MEDIAN_PRUNER_STARTUP_TRIALS
            if model_name != "xgb"
            else None
        ),
        "selection_metric": "average_precision",
        "optuna_sampler": "TPESampler",
        "data_split_method": config.SPLIT_METHOD,
        "data_split_fractions": config.SPLIT_FRACTIONS,
        "run_seeds": [random_state + index for index in range(runs)],
        "ef_fraction": config.EF_FRACTION,
        "bedroc_alpha": config.BEDROC_ALPHA,
        "hardware_file": experiment_dir / "hardware.json",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    write_json(experiment_dir / "experiment.json", experiment_config)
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

    try:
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
    except Exception as error:
        experiment_config.update(
            {
                "status": "failed",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "failure": {
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            }
        )
        write_json(experiment_dir / "experiment.json", experiment_config)
        raise

    mean_summary = {
        "optimization": _mean_numeric_fields(
            [result["optimization"] for result in results]
        ),
        "training_metrics": _mean_numeric_fields(
            [result["training"]["metrics"] for result in results]
        ),
        "training_resources": _mean_numeric_fields(
            [result["training"]["resources"] for result in results]
        ),
        "inference_metrics": _mean_numeric_fields(
            [result["inference"]["metrics"] for result in results]
        ),
        "inference_resources": _mean_numeric_fields(
            [result["inference"]["resources"] for result in results]
        ),
    }
    print("\n" + "=" * 72)
    print(f"Resumo: {model_name.upper()} | {dataset_name}")
    for result in results:
        metrics = result["inference"]["metrics"]
        values = " | ".join(
            f"{name}={metrics[name]:.6f}" for name in METRIC_KEYS
        )
        print(f"Execução {result['run']} (seed={result['seed']}): {values}")
    print("Média das execuções:")
    print("Médias da otimização:")
    for metric_name, mean_value in mean_summary["optimization"].items():
        print(f"  {metric_name}: {mean_value:.6f}")
    print("Médias do treino:")
    for metric_name, mean_value in mean_summary["training_metrics"].items():
        print(f"  métrica/{metric_name}: {mean_value:.6f}")
    for metric_name, mean_value in mean_summary["training_resources"].items():
        print(f"  recurso/{metric_name}: {mean_value:.6f}")
    print("Médias da inferência:")
    for section in ("inference_metrics", "inference_resources"):
        for metric_name, mean_value in mean_summary[section].items():
            print(f"  {metric_name}: {mean_value:.6f}")
    print("=" * 72)

    summary = {
        "experiment_id": experiment_id,
        "model": model_name,
        "dataset": dataset_name,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": results,
        "mean_metrics": mean_summary,
        "output_dir": experiment_dir,
    }
    write_json(experiment_dir / "summary.json", summary)
    experiment_config.update(
        {
            "status": "completed",
            "finished_at_utc": summary["finished_at_utc"],
        }
    )
    write_json(experiment_dir / "experiment.json", experiment_config)
    report_files = generate_experiment_sources(experiment_dir)
    summary["report_csvs"] = report_files
    write_json(experiment_dir / "summary.json", summary)
    print("CSVs para tabelas e gráficos:")
    for report_name, report_path in report_files.items():
        print(f"  {report_name}: {report_path}")
    return summary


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
    """Executa e registra em arquivo a saída legível do experimento."""
    if model_name not in config.MODELS:
        raise ValueError(f"Modelo não suportado: {model_name}")
    if dataset_name not in config.DATASETS:
        raise ValueError(f"Dataset não suportado: {dataset_name}")
    if runs <= 0 or n_trials <= 0 or max_epochs <= 0:
        raise ValueError("runs, n_trials e max_epochs devem ser positivos.")
    if model_name == "xgb" and use_median_pruner:
        raise ValueError("MedianPruner está disponível apenas para MLP e GIN.")

    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    log_path = (
        output_root / dataset_name / model_name / experiment_id / "experiment.log"
    )
    with _capture_terminal_output(log_path):
        print(f"Log do experimento: {log_path}")
        return _run_experiment(
            model_name=model_name,
            dataset_name=dataset_name,
            runs=runs,
            n_trials=n_trials,
            max_epochs=max_epochs,
            random_state=random_state,
            use_median_pruner=use_median_pruner,
            output_root=output_root,
            experiment_id=experiment_id,
        )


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
