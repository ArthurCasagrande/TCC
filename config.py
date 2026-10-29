from pathlib import Path

# Caminhos base
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"

# Datasets que serão utilizados no trabalho
DATASETS = ["bace", "hiv", "sars_cov2_vitro", "sars_cov2_3clpro"]