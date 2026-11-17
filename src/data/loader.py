import config 
import numpy as np 
import torch 
from torch_geometric.data import Data

def load_data(dataset_name: str, model_type: str): 
    """Carrega as divisões pré-processadas em data/processed/<dataset_name>/<model_type>/.
    - Para model_type == 'classical': Retorna (X_train, y_train, X_val, y_val, X_test, y_test) como NumPy arrays. 
    - Para model_type == 'graph': Retorna (train_graphs, val_graphs, test_graphs) como listas de PyG Data. """ 
    
    processed_dir = config.DATA_PROCESSED / dataset_name / model_type
    
    if model_type == 'classical': 
        splits = []
        for split in ("train", "val", "test"):
            file_path = processed_dir / f"{split}.npz"
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Arquivo de dados clássicos não encontrado: {file_path}"
                )
            with np.load(file_path) as data:
                splits.extend((data["X"], data["y"]))
        return tuple(splits)
    
    elif model_type == 'graph': 
        graph_splits = []
        for split in ("train", "val", "test"):
            file_path = processed_dir / f"{split}.pt"
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Arquivo de grafos não encontrado: {file_path}"
                )
            graph_data = torch.load(file_path, weights_only=True)
            graph_splits.append([Data(**graph) for graph in graph_data])
        return tuple(graph_splits)
    else: 
        raise ValueError(f'Tipo de modelo desconhecido: {model_type}')