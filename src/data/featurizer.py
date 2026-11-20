import config 
from pathlib import Path 
import numpy as np 
import pandas as pd 
from rdkit import Chem 
#from rdkit.Chem import AllChem 
from rdkit.Chem import rdFingerprintGenerator
import torch 
from torch_geometric.data import Data 

# ----------------------------------------------------------------------------- 
# 1. FUNÇÕES PARA GERAR MORGAN FINGERPRINTS (ECFP4 - 2048 BITS) 
# ----------------------------------------------------------------------------- 

def smiles_to_ecfp4(smiles: str, n_bits: int = config.FP_LENGTH, radius: int = config.FP_RADIUS): 
    """Converte uma cadeia SMILES em um vetor numérico ECFP4.""" 
    
    mol = Chem.MolFromSmiles(smiles) 
    
    if mol is None: 
        return None 
    
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = mfpgen.GetFingerprint(mol)
    return np.array(fp, dtype=np.int8) 

def process_classical_dataset(dataset_dir: Path, output_dir: Path): 
    """Gera os fingerprints ECFP4 e salva train, val e test em .npz.""" 
    
    print(' - Gerando ECFP4...') 
    train_df = pd.read_csv(dataset_dir / 'train.csv') 
    val_df = pd.read_csv(dataset_dir / 'val.csv') 
    test_df = pd.read_csv(dataset_dir / 'test.csv') 

    def extract_features(df, split_name):
        X, y = [], [] 
        invalid_smiles = 0
        for _, row in df.iterrows(): 
            fp = smiles_to_ecfp4(row['Drug']) 
            if fp is None:
                invalid_smiles += 1
                continue
            X.append(fp)
            y.append(row['Y'])
        if invalid_smiles:
            print(f" [AVISO] {invalid_smiles} SMILES inválidos ignorados em {split_name}.")
        if not X:
            raise ValueError(f"Nenhum fingerprint válido encontrado em {split_name}.")
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64) 

    X_train, y_train = extract_features(train_df, "treino")
    X_val, y_val = extract_features(val_df, "validação")
    X_test, y_test = extract_features(test_df, "teste")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "train.npz", X=X_train, y=y_train) 
    np.savez_compressed(output_dir / "val.npz", X=X_val, y=y_val) 
    np.savez_compressed(output_dir / "test.npz", X=X_test, y=y_test)
    
    print(f" [OK] Salvo em '{output_dir}'")


# ----------------------------------------------------------------------------- 
# 2. FUNÇÕES PARA CONVERTER MOLÉCULAS EM GRAFOS (PYTORCH GEOMETRIC) 
# ----------------------------------------------------------------------------- 

def smiles_to_graph(smiles: str, label: int): 
    """Converte SMILES em um objeto torch_geometric.data.Data contendo atributos de nós e arestas.""" 
    
    mol = Chem.MolFromSmiles(smiles) 
    
    if mol is None: 
        return None 
    
    # Extração de Atributos dos Átomos (Nós) 
    atom_features = [] 
    for atom in mol.GetAtoms(): 
        features = [ 
            atom.GetAtomicNum(), # Número atômico 
            atom.GetDegree(), # Grau de conectividade 
            atom.GetFormalCharge(), # Carga formal 
            int(atom.GetHybridization()), # Hibridização 
            1.0 if atom.GetIsAromatic() else 0.0, # Aromaticidade 
        ] 
        atom_features.append(features) 
    x = torch.tensor(atom_features, dtype=torch.float32) 

    # Extração de Conectividade e Atributos das Ligações (Arestas) 
    edge_indices = [] 
    edge_features = [] 
    for bond in mol.GetBonds(): 
        i = bond.GetBeginAtomIdx() 
        j = bond.GetEndAtomIdx() 
        # Ligações em grafos moleculares são bidirecionais. Cada ligação não direcionada é representada por duas arestas direcionadas, uma em cada sentido
        bond_type = bond.GetBondTypeAsDouble() 
        is_conjugated = 1.0 if bond.GetIsConjugated() else 0.0 

        # Aresta i -> j 
        edge_indices.append([i, j]) 
        edge_features.append([bond_type, is_conjugated]) 

        # Aresta j -> i 
        edge_indices.append([j, i]) 
        edge_features.append([bond_type, is_conjugated]) 

    if len(edge_indices) == 0: 
        edge_index = torch.empty((2, 0), dtype=torch.long) 
        edge_attr = torch.empty((0, 2), dtype=torch.float32) 
    else: 
        edge_index = ( torch.tensor(edge_indices, dtype=torch.long).t().contiguous() ) 
        edge_attr = torch.tensor(edge_features, dtype=torch.float32) 

    y = torch.tensor([label], dtype=torch.float32) 

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

def process_graph_dataset(dataset_dir: Path, output_dir: Path): 
    """Lê os CSVs divididos, converte cada molécula em objeto PyG Data e salva em arquivo .pt.""" 
    
    print(' - Converter moléculas em Grafos PyG...') 
    train_df = pd.read_csv(dataset_dir / 'train.csv') 
    val_df = pd.read_csv(dataset_dir / 'val.csv') 
    test_df = pd.read_csv(dataset_dir / 'test.csv') 

    def build_graph_list(df, split_name):
        graphs = [] 
        invalid_smiles = 0
        for _, row in df.iterrows(): 
            g = smiles_to_graph(row['Drug'], row['Y']) 
            if g is None:
                invalid_smiles += 1
                continue
            graphs.append(g)
        if invalid_smiles:
            print(f" [AVISO] {invalid_smiles} SMILES inválidos ignorados em {split_name}.")
        if not graphs:
            raise ValueError(f"Nenhum grafo válido encontrado em {split_name}.")
        return graphs 

    train_graphs = build_graph_list(train_df, "treino")
    val_graphs = build_graph_list(val_df, "validação")
    test_graphs = build_graph_list(test_df, "teste")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, graphs in (
        ("train", train_graphs),
        ("val", val_graphs),
        ("test", test_graphs),
    ):
        graph_data = [graph.to_dict() for graph in graphs]
        torch.save(graph_data, output_dir / f"{split}.pt")
    print(f" [OK] Salvo em '{output_dir}'")


# ----------------------------------------------------------------------------- 
# 3. EXECUTOR PRINCIPAL DE FEATURIZAÇÃO 
# ----------------------------------------------------------------------------- 

def featurize_all(): 
    """Salva os fingerprints em .npz e os grafos em .pt, separados por divisão.""" 
    
    print('==================================================') 
    print('INICIANDO FEATURIZAÇÃO (ECFP4 E GRAFOS)') 
    print('==================================================') 
    
    for dataset_name in config.DATASETS: 
        print(f'> Processando {dataset_name}:') 
        raw_dataset_dir = config.DATA_RAW / dataset_name 
        if not raw_dataset_dir.exists(): 
            print(f' [ERRO] Diretorio {raw_dataset_dir} nao encontrado.') 
            continue 

        # 1. Processa vetores ECFP4 para os modelos clássicos 
        classical_out = config.DATA_PROCESSED / dataset_name / "classical"
        process_classical_dataset(raw_dataset_dir, classical_out) 

        # 2. Processa Grafos para as GNNs 
        graph_out = config.DATA_PROCESSED / dataset_name / "graph"
        process_graph_dataset(raw_dataset_dir, graph_out) 
    print('==================================================') 

if __name__ == '__main__': 
    featurize_all()