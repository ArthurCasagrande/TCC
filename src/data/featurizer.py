from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

def smiles_to_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Converte uma string SMILES em um vetor de Fingerprint (Morgan/ECFP)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((1,), dtype=int)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def smiles_to_graph(smiles: str):
    """Converte SMILES para estrutura de Grafo (para PyTorch Geometric / DGL)."""
    # Lógica de conversão: átomos -> nós, ligações -> arestas
    pass