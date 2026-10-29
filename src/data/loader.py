from tdc.single_pred import Tox, ADME
import config

def load_tdc_dataset(name: str, split_type: str = "scaffold"):
    """
    Carrega o dataset via TDC e aplica o split Cold-Start/Scaffold sem data leakage.
    """
    if name == "bace":
        data = ADME(name="BACE")
    # Adicionar os outros datasets conforme necessário...
    
    split = data.get_split(method=split_type)
    return split['train'], split['valid'], split['test']