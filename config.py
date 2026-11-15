from pathlib import Path

# Caminhos base
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_LOGS = RESULTS_DIR / "logs"
RESULTS_METRICS = RESULTS_DIR / "metrics"

# Datasets suportados pelo projeto no TDC
DATASETS = ["HIV", "SARSCoV2_InVitro" ] 

# Modelos (mapeia a string do CLI para a função de otimização) 
MODELS = {
    'rf': ('classical', 'src.models.random_forest', 'optimize_rf'), 
    'mlp': ('classical', 'src.models.mlp', 'optimize_mlp'), 
    'gin': ('graph', 'src.models.gin', 'optimize_gin')    
}

# Configurações de treinamento
RANDOM_SEED = 42
MAX_EPOCHS = 100
NUM_TRIALS = 50

# Parâmetros dos Fingerprints ECFP4
FP_RADIUS = 2
FP_LENGTH = 2048