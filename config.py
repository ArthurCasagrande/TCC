from pathlib import Path

# Caminhos base
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"

DATA_HIV_FP = DATA_PROCESSED / "HIV" / "classical"
DATA_HIV_GRAPH = DATA_PROCESSED / "HIV" / "graph"
DATA_COV_FP = DATA_PROCESSED / "SARSCoV2_InVitro" / "classical"
DATA_COV_GRAPH = DATA_PROCESSED / "SARSCoV2_InVitro" / "graph"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_LOGS = RESULTS_DIR / "logs"
RESULTS_METRICS = RESULTS_DIR / "metrics"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
EXPERIMENT_REPORT_INPUT_DIR = EXPERIMENTS_DIR / "report_inputs"
AGGREGATED_EXPERIMENT_REPORTS_DIR = EXPERIMENTS_DIR / "aggregated_reports"

# Datasets suportados pelo projeto no TDC
DATASETS = ["HIV", "SARSCoV2_InVitro" ] 

# Modelos (mapeia a string do CLI para a função de otimização) 
MODELS = {
    'xgb': ('classical', 'src.models.extreme_gradient_boost', 'optimize_xgb'), 
    'mlp': ('classical', 'src.models.multi_layer_perceptron', 'optimize_mlp'), 
    'gin': ('graph', 'src.models.graph_isomorphism_network', 'optimize_gin')    
}

# Configurações de treinamento
RANDOM_SEED = 42
SPLIT_METHOD = "scaffold"
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
MAX_EPOCHS = 60  # 20 para testes rápidos
NUM_TRIALS = 12 # 5 para testes rápidos
EXPERIMENT_REPEATS = 3

EARLY_STOPPING_PATIENCE = 10 # Implementado para MLP e GIN
OPTUNA_MEDIAN_PRUNER_ENABLED = False # MedianPruner desligado por padrão. Implementado para MLP e GIN
OPTUNA_MEDIAN_PRUNER_WARMUP_EPOCHS = 5
OPTUNA_MEDIAN_PRUNER_STARTUP_TRIALS = 2 # Primeiros trials não são podados, mesmo que o warmup seja atingido.

MLP_PREDICT_BATCH_SIZE = 1024
GIN_PREDICT_BATCH_SIZE = 128

# Parâmetros dos Fingerprints ECFP4
FP_RADIUS = 2
FP_LENGTH = 2048

# Parametros para as métricas
EF_FRACTION = 0.1 # 10%
BEDROC_ALPHA = 20.0