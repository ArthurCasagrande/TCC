import config 
import optuna 
import numpy as np 
from sklearn.svm import SVC 
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS

def build_svm_model(params, random_state): 
    """Instancia o Support Vector Classifier com probabilidade habilitada.""" 
    return SVC(**params, probability=True, random_state=random_state) 

# Criar uma optimize_model genérica que recebe o modelo como argumento e otimiza os hiperparâmetros.
# Salvar os params fora da função objective para que possam ser acessados pela função genérica.
def optimize_svm(X_train, y_train, X_val, y_val, n_trials=n_trials, random_state=random_state): 
    """ Executa a otimização de hiperparâmetros da SVM via Optuna focando em maximizar a PR-AUC. As faixas de busca são fundamentadas na literatura (Jiang 2021, He 2021, Wu 2018). """ 

    best_model = None
    best_score = float("-inf")

    def objective(trial): 
        nonlocal best_model, best_score

        params = { 
            'C': trial.suggest_float('C', 1e-2, 1e2, log=True), 
            'kernel': trial.suggest_categorical('kernel', ['rbf', 'linear']), 
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']), 
            'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced']) 
        } 

        model = build_svm_model(params, random_state=random_state) 
        model.fit(X_train, y_train) 
        probas = np.asarray(model.predict_proba(X_val)) 
        val_probs = probas[:, 1] 
        score = float(average_precision_score(y_val, val_probs)) 

        if score > best_score: 
            best_score = score 
            best_model = model 

        return score 

    sampler = optuna.samplers.TPESampler(seed=random_state) 
    study = optuna.create_study(direction='maximize', sampler=sampler) 
    study.optimize(objective, n_trials=n_trials) 

    if best_model is None: 
        raise RuntimeError("A otimização da SVM não produziu um modelo válido.") 

    return best_model, study.best_params