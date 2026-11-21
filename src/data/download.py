import config 
from pathlib import Path 
#import pandas as pd 
from tdc.single_pred import HTS

# Mapeamento dos datasets para suas respectivas classes no TDC 
TDC_DATASET_MAPPING = { 
    'HIV': (HTS, 'HIV'), 
    'SARSCoV2_InVitro': (HTS, 'sarscov2_vitro_touret'), 
} 

def download_and_split_dataset(dataset_name: str, output_dir: Path): 
    """Baixa o dataset do TDC, aplica o Scaffold Split (80:10:10) e salva em data/raw/.""" 
    
    if dataset_name not in TDC_DATASET_MAPPING: 
        raise ValueError(f'Dataset {dataset_name} não suportado.') 
    
    tdc_class, tdc_name = TDC_DATASET_MAPPING[dataset_name] 
    print(f'> Baixando dataset {dataset_name} via TDC ({tdc_class.__name__})...')

    # Carrega a base via TDC 
    data_loader = tdc_class(name=tdc_name, path=str(config.DATA_RAW)) 

    # Executa o Scaffold Split 8:1:1 (80% treino, 10% validação, 10% teste) 
    print(
        f"> Aplicando {config.SPLIT_METHOD} split "
        f"({config.SPLIT_FRACTIONS}) com seed={config.RANDOM_SEED}..."
    )
    split_data = data_loader.get_split(
        method=config.SPLIT_METHOD,
        seed=config.RANDOM_SEED,
        frac=list(config.SPLIT_FRACTIONS),
    )
    dataset_dir = output_dir / dataset_name 
    dataset_dir.mkdir(parents=True, exist_ok=True) 

    # Salva os DataFrames de cada divisão 
    split_data['train'].to_csv(dataset_dir / 'train.csv', index=False) 
    split_data['valid'].to_csv(dataset_dir / 'val.csv', index=False) 
    split_data['test'].to_csv(dataset_dir / 'test.csv', index=False) 
    print( f" [OK] {dataset_name} salvo em '{dataset_dir}' (Treino:" f' {len(split_data["train"])}, Val: {len(split_data["valid"])}, Teste:' f' {len(split_data["test"])})' ) 

def download_all(): 
    """Executa o download e split de todos os datasets suportados.""" 
    print('==================================================') 
    print('INICIANDO DOWNLOAD E SCAFFOLD SPLIT DOS DATASETS') 
    print('==================================================') 
    for dataset_name in config.DATASETS: 
        download_and_split_dataset(dataset_name, config.DATA_RAW) 
    print('==================================================') 

if __name__ == '__main__': 
    download_all()