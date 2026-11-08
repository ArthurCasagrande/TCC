from pathlib import Path

# Caminhos base
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_LOGS = RESULTS_DIR / "logs"
RESULTS_METRICS = RESULTS_DIR / "metrics"

# Datasets que serão utilizados no trabalho
DATASETS = ["clintox", "hiv", "sars_cov2_vitro", "sars_cov2_3clpro"]

# Configurações de treinamento
RANDOM_SEED = 42
MAX_EPOCHS = 100
NUM_TRIALS = 50