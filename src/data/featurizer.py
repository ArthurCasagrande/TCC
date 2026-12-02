import config 
from pathlib import Path 
import numpy as np 
import pandas as pd 
from rdkit import Chem 
#from rdkit.Chem import AllChem 
from rdkit.Chem import rdFingerprintGenerator
import torch 
from torch_geometric.data import Data 

SPLIT_METADATA_COLUMNS = (
    "source_row_index",
    "drug_id",
    "smiles",
    "true_label",
)


def _read_split(dataset_dir: Path, split_name: str) -> pd.DataFrame:
    csv_path = dataset_dir / f"{split_name}.csv"
    frame = pd.read_csv(csv_path, dtype={"Drug_ID": "string"})
    required_columns = {"Drug_ID", "Drug", "Y"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path} não contém as colunas obrigatórias: "
            f"{', '.join(sorted(missing_columns))}"
        )
    return frame


def _metadata_record(row: pd.Series, source_row_index: int) -> dict[str, object]:
    raw_drug_id = row["Drug_ID"]
    if pd.isna(raw_drug_id) or not str(raw_drug_id).strip():
        raise ValueError(
            f"Drug_ID ausente na linha {source_row_index} do conjunto."
        )

    label = pd.to_numeric(row["Y"], errors="coerce")
    if pd.isna(label) or label not in (0, 1):
        raise ValueError(
            f"Rótulo inválido na linha {source_row_index} do conjunto."
        )

    return {
        "source_row_index": int(source_row_index),
        "drug_id": str(raw_drug_id).strip(),
        "smiles": str(row["Drug"]),
        "true_label": int(label),
    }


def _validate_unique_drug_ids(
    metadata: list[dict[str, object]], split_name: str
) -> None:
    drug_ids = [str(record["drug_id"]) for record in metadata]
    if len(drug_ids) != len(set(drug_ids)):
        raise ValueError(
            f"Drug_ID duplicado entre as moléculas válidas de {split_name}."
        )


def _save_split_metadata(
    output_dir: Path,
    split_name: str,
    metadata: list[dict[str, object]],
) -> None:
    pd.DataFrame(metadata, columns=SPLIT_METADATA_COLUMNS).to_csv(
        output_dir / f"{split_name}_metadata.csv",
        index=False,
    )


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
    train_df = _read_split(dataset_dir, "train")
    val_df = _read_split(dataset_dir, "val")
    test_df = _read_split(dataset_dir, "test")

    def extract_features(df, split_name):
        X, y, metadata = [], [], []
        invalid_smiles = 0
        for source_row_index, row in df.iterrows():
            fp = smiles_to_ecfp4(row['Drug']) 
            if fp is None:
                invalid_smiles += 1
                continue
            molecule_metadata = _metadata_record(row, source_row_index)
            X.append(fp)
            y.append(molecule_metadata["true_label"])
            metadata.append(molecule_metadata)
        if invalid_smiles:
            print(f" [AVISO] {invalid_smiles} SMILES inválidos ignorados em {split_name}.")
        if not X:
            raise ValueError(f"Nenhum fingerprint válido encontrado em {split_name}.")
        _validate_unique_drug_ids(metadata, split_name)
        return (
            np.array(X, dtype=np.float32),
            np.array(y, dtype=np.int64),
            metadata,
        )

    X_train, y_train, train_metadata = extract_features(train_df, "treino")
    X_val, y_val, val_metadata = extract_features(val_df, "validação")
    X_test, y_test, test_metadata = extract_features(test_df, "teste")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "train.npz", X=X_train, y=y_train) 
    np.savez_compressed(output_dir / "val.npz", X=X_val, y=y_val) 
    np.savez_compressed(output_dir / "test.npz", X=X_test, y=y_test)
    for split_name, metadata in (
        ("train", train_metadata),
        ("val", val_metadata),
        ("test", test_metadata),
    ):
        _save_split_metadata(output_dir, split_name, metadata)
    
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
        bond_type = bond.GetBondTypeAsDouble() # Tipo de ligação
        is_conjugated = 1.0 if bond.GetIsConjugated() else 0.0  # Conjugação da ligação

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
    train_df = _read_split(dataset_dir, "train")
    val_df = _read_split(dataset_dir, "val")
    test_df = _read_split(dataset_dir, "test")

    def build_graph_list(df, split_name):
        graphs, metadata = [], []
        invalid_smiles = 0
        for source_row_index, row in df.iterrows():
            g = smiles_to_graph(row['Drug'], row['Y']) 
            if g is None:
                invalid_smiles += 1
                continue
            molecule_metadata = _metadata_record(row, source_row_index)
            graphs.append(g)
            metadata.append(molecule_metadata)
        if invalid_smiles:
            print(f" [AVISO] {invalid_smiles} SMILES inválidos ignorados em {split_name}.")
        if not graphs:
            raise ValueError(f"Nenhum grafo válido encontrado em {split_name}.")
        _validate_unique_drug_ids(metadata, split_name)
        return graphs, metadata

    train_graphs, train_metadata = build_graph_list(train_df, "treino")
    val_graphs, val_metadata = build_graph_list(val_df, "validação")
    test_graphs, test_metadata = build_graph_list(test_df, "teste")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, graphs, metadata in (
        ("train", train_graphs, train_metadata),
        ("val", val_graphs, val_metadata),
        ("test", test_graphs, test_metadata),
    ):
        graph_data = [graph.to_dict() for graph in graphs]
        torch.save(graph_data, output_dir / f"{split}.pt")
        _save_split_metadata(output_dir, split, metadata)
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