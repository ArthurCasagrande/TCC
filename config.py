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
DATASETS = ["HIV", "ClinTox", "SARSCoV2_3CLPro", "SARSCoV2_InVitro" ] 

# Modelos (mapeia a string do CLI para a função de otimização) 
MODELS = {
    'dt': ('classical', 'src.models.decision_tree', 'optimize_dt'), 
    'gnb': ('classical', 'src.models.gaussian_nb', 'optimize_gnb'), 
    'svm': ('classical', 'src.models.svm', 'optimize_svm'), 
    'rf': ('classical', 'src.models.random_forest', 'optimize_rf'), 
    'xgb': ('classical', 'src.models.xgboost_model', 'optimize_xgb'), 
    'mlp': ('classical', 'src.models.mlp', 'optimize_mlp'), 
    'mpnn': ('graph', 'src.models.mpnn', 'optimize_mpnn'),
    'gat': ('graph', 'src.models.gat', 'optimize_gat'), 
    'gin': ('graph', 'src.models.gin', 'optimize_gin')    
}

# Configurações de treinamento
RANDOM_SEED = 42
MAX_EPOCHS = 100
NUM_TRIALS = 50

# Parâmetros dos Fingerprints ECFP4
FP_RADIUS = 2
FP_LENGTH = 2048