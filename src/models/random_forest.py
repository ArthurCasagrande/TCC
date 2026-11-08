import config 
import optuna 
import numpy as np 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS

def build_rf_model(params, random_state): 
    """Instancia o RandomForestClassifier com os hiperparâmetros passados.""" 
    return RandomForestClassifier(**params, random_state=random_state, n_jobs=-1) 

def optimize_rf(X_train, y_train, X_val, y_val, n_trials=n_trials, random_state=random_state): 
    """ Executa a otimização de hiperparâmetros da Floresta Aleatória via Optuna focando em maximizar a PR-AUC. As faixas de busca são fundamentadas na literatura (Jiang 2021, He 2021, Adamczyk 2022). """ 
    best_model = None 
    best_score = float("-inf") 

    def objective(trial): 
        nonlocal best_model, best_score 

        params = { 
            "n_estimators": trial.suggest_int("n_estimators", 50, 500, step=50), 
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]), 
            "max_depth": trial.suggest_int("max_depth", 3, 30), 
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20), 
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20), 
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]), 
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]) 
        } 

        model = build_rf_model(params, random_state=random_state) 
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
        raise RuntimeError("A otimização do Random Forest não produziu um modelo válido.") 

    return best_model, study.best_params