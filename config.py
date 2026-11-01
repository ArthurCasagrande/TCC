from pathlib import Path

# Caminhos base
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_LOGS = RESULTS_DIR / "logs"
RESULTS_METRICS = RESULTS_DIR / "metrics"
RANDOM_SEED = 42

# Datasets que serão utilizados no trabalho
DATASETS = ["clintox", "hiv", "sars_cov2_vitro", "sars_cov2_3clpro"]