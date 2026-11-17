from src.data.download import download_all 
from src.data.featurizer import featurize_all 

def main(): 
    print("=== INICIANDO PREPARAÇÃO COMPLETA DOS DATASETS DO TCC ===") 
    download_all() 
    featurize_all() 
    print("=== PREPARAÇÃO CONCLUÍDA COM SUCESSO! ===") 
    print( "Os arquivos estão prontos em 'data/processed/' para serem enviados ao" " PCAD." ) 

if __name__ == "__main__": 
    main()