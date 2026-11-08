import logging 
from pathlib import Path 

def setup_logger(model_name: str, dataset_name: str, log_dir: Path): 
    """Configura o sistema de logs para gravar em arquivo e exibir no console simultaneamente.""" 
    
    log_dir.mkdir(parents=True, exist_ok=True) 
    log_file = log_dir / f'{model_name}_{dataset_name}.log' 
    
    logger = logging.getLogger(f'{model_name}_{dataset_name}') 
    logger.setLevel(logging.INFO) 
    
    # Evita duplicar handlers se o logger já existir 
    if not logger.handlers: 
        # Handler para arquivo .log 
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8') 
        file_formatter = logging.Formatter( '%(asctime)s - %(levelname)s - %(message)s' ) 
        file_handler.setFormatter(file_formatter) 
        logger.addHandler(file_handler) 
        
        # Handler para console (stdout) 
        console_handler = logging.StreamHandler() 
        console_formatter = logging.Formatter('%(message)s') 
        console_handler.setFormatter(console_formatter) 
        logger.addHandler(console_handler) 
    
    return logger