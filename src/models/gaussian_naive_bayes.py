import config 
import optuna 
import numpy as np 
from sklearn.naive_bayes import GaussianNB 
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS

def build_gnb_model(params): 
    """Instancia o Gaussian Naive Bayes com os hiperparâmetros passados.""" 
    return GaussianNB(**params)

def optimize_gnb(X_train, y_train, X_val, y_val, n_trials=n_trials, random_state=random_state):
    """Executa a otimização de hiperparâmetros do GaussianNB via Optuna focando na PR-AUC. 
    A faixa de var_smoothing é ajustada em escala logarítmica (He et al., 2021). """ 
    
    best_model = None 
    best_score = float("-inf") 
    
    def objective(trial): 
        nonlocal best_model, best_score 
        
        params = { 
            "var_smoothing": trial.suggest_float("var_smoothing", 1e-11, 1e-1, log=True) 
        } 
        
        model = build_gnb_model(params) 
        model.fit(X_train, y_train) 
        probas = np.asarray(model.predict_proba(X_val)) 
        val_probs = probas[:, 1] 
        score = float(average_precision_score(y_val, val_probs)) 
        
        if score > best_score: 
            best_score = score 
            best_model = model 

        return score 

    sampler = optuna.samplers.TPESampler(seed=random_state) 
    study = optuna.create_study(direction="maximize", sampler=sampler) 
    study.optimize(objective, n_trials=n_trials) 

    if best_model is None: 
        raise RuntimeError("A otimização do GNB não produziu um modelo válido.") 

    return best_model, study.best_params