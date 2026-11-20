#best_model, best_params = optimize_dt(X_train, y_train, X_val, y_val)
#test_probs = best_model.predict_proba(X_test)[:, 1]
#test_score = average_precision_score(y_test, test_probs)

'''import time

from src.utils.profiling import ResourceProfiler

profiler = ResourceProfiler()

for i in range(5):
    profiler.start()
    # Simulate some work here
    time.sleep(10)  # Replace with actual code to profile
    results = profiler.stop()
    print(f"Run {i+1}: {results}")
'''

'''
# main.py 
import argparse 
import importlib 
import config 
from src.utils.profiling import ResourceProfiler 

def parse_args(): 
    parser = argparse.ArgumentParser(description="Pipeline de Experimentos do TCC em Virtual Screening") 
    parser.add_argument('--model', type=str, required=True, choices=config.MODELS.keys(), help="Modelo a ser treinado (ex: dt, rf, xgb, gat, mpnn)") 
    parser.add_argument('--dataset', type=str, required=True, choices=config.DATASETS, help="Dataset a ser utilizado (ex: HIV, ClinTox, SARSCoV2_3CLPro)") 
    return parser.parse_args() 

def main(): 
    args = parse_args() 
    print(f"=== Executando Experimento: Modelo={args.model.upper()} | Dataset={args.dataset} ===") 

    # 1. Carregamento dinâmico da função de otimização do modelo escolhido 
    model_type, module_path, func_name = config.MODELS[args.model] 
    module = importlib.import_module(module_path) 
    optimize_fn = getattr(module, func_name) 

    # 2. Carregamento dos dados (Retorna representações baseadas em ECFP ou Grafos dependendo de model_type) 
    # Exemplo: se model_type == 'classical' carrega NumPy, se 'graph' carrega PyG DataLoaders 
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(args.dataset, model_type) 

    profiler = ResourceProfiler() 

    # 3. ETAPA DE TREINAMENTO (Transparente e Aberta) 
    print("Iniciando busca de hiperparâmetros e treinamento...") 
    profiler.start() 
    best_model, best_params = optimize_fn(X_train, y_train, X_val, y_val, n_trials=config.NUM_TRIALS) 
    train_metrics = profiler.stop() 

    # 4. ETAPA DE INFERÊNCIA (Transparente e Aberta) 
    print("Iniciando inferência no conjunto de teste...") 
    n_test_samples = len(y_test) 
    profiler.start() 
    if model_type == 'classical': 
        test_probs = best_model.predict_proba(X_test)[:, 1] 
    else: 
        # Redes Neurais / GNNs 
        test_probs = best_model(X_test) 
    infer_metrics = profiler.stop(n_samples=n_test_samples) 

    # 5. Cálculo das Métricas Preditivas e Salvamento Incremental no CSV 
    metrics = compute_metrics(y_test, test_probs) 
    save_results(args.model, args.dataset, metrics, train_metrics, infer_metrics) 

    print("=== Experimento concluído com sucesso! ===") 

if __name__ == "__main__": 
    main()

'''

'''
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
'''


'''from src.models.multi_layer_perceptron import optimize_mlp
from src.data.loader import load_data

dataset = load_data("HIV", "classical")
print(dataset.__contains__("X_train"))'''

'''X_train, y_train, X_val, y_val, X_test, y_test = dataset
mlp = optimize_mlp(X_train, y_train, X_val, y_val)'''


print(1e-4)
