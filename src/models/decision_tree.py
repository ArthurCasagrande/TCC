import config
import optuna 
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED

def build_dt_model(params, random_state):
    """Instancia a Decision Tree com os hiperparâmetros passados."""
    return DecisionTreeClassifier(**params, random_state=random_state)

def optimize_dt(X_train, y_train, X_val, y_val, n_trials=50, random_state=random_state): 
    """ Executa a otimização de hiperparâmetros via Optuna focando em maximizar a PR-AUC. 
    As faixas de busca são fundamentadas na literatura (Jiang 2021, He 2021, Adamczyk 2022). """ 

    best_model = None
    best_score = float("-inf")
    
    def objective(trial): 
        nonlocal best_model, best_score

        params = { 
            'criterion': trial.suggest_categorical('criterion', ['gini', 'entropy']), 
            'max_depth': trial.suggest_int('max_depth', 3, 30), 
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20), 
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20), 
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]), 
            'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced']) 
        } 
        
        model = build_dt_model(params, random_state=random_state) 
        model.fit(X_train, y_train) # Calcula a probabilidade da classe positiva (ativos) 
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
        raise RuntimeError("A otimização não produziu um modelo válido.")

    return best_model, study.best_params


#best_model, best_params = optimize_dt(X_train, y_train, X_val, y_val)
#test_probs = best_model.predict_proba(X_test)[:, 1]
#test_score = average_precision_score(y_test, test_probs)