import config 
import numpy as np 
import torch 

def load_data(dataset_name: str, model_type: str): 
    """Carrega os dados pré-processados salvos em data/processed/. 
    - Para model_type == 'classical': Retorna (X_train, y_train, X_val, y_val, X_test, y_test) como NumPy arrays. 
    - Para model_type == 'graph': Retorna (train_graphs, val_graphs, test_graphs) como listas de PyG Data. """ 
    
    processed_dir = config.DATA_PROCESSED 
    
    if model_type == 'classical': 
        file_path = processed_dir / f"{dataset_name}_classical.npz"
        if not file_path.exists(): 
            raise FileNotFoundError(f"Arquivo de dados clássicos não encontrado: {file_path}") 
        
        data = np.load(file_path) 
        return ( 
            data['X_train'], 
            data['y_train'], 
            data['X_val'], 
            data['y_val'], 
            data['X_test'], 
            data['y_test']
        ) 
    
    elif model_type == 'graph': 
        file_path = processed_dir / f'{dataset_name}_graph.pt' 
        if not file_path.exists(): 
            raise FileNotFoundError( f'Arquivo de grafos não encontrado: {file_path}' ) 
        
        graph_data = torch.load(file_path) 
        return ( 
            graph_data['train_graphs'], 
            graph_data['val_graphs'], 
            graph_data['test_graphs'], 
        ) 
    else: 
        raise ValueError(f'Tipo de modelo desconhecido: {model_type}')