import config 
import optuna 
import numpy as np 
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS

def build_xgb_model(params, random_state): 
    """Instancia o XGBClassifier com os hiperparâmetros passados.""" 
    return XGBClassifier(**params, random_state=random_state, n_jobs=-1, eval_metric='logloss', use_label_encoder=False) 

def optimize_xgb(X_train, y_train, X_val, y_val, n_trials=n_trials, random_state=random_state): 
    """ Executa a otimização de hiperparâmetros do XGBoost via Optuna focando em maximizar a PR-AUC. As faixas de busca são fundamentadas na literatura (Chen & Guestrin 2016, Jiang 2021, He 2021). """ 
    best_model = None 
    best_score = float("-inf") 

    def objective(trial): 
        nonlocal best_model, best_score 

        params = { 
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True), #Contínuo
            "n_estimators": trial.suggest_int("n_estimators", 50, 500, step=50), #Discreto
            "max_depth": trial.suggest_int("max_depth", 3, 10), #Discreto
            "subsample": trial.suggest_float("subsample", 0.6, 1.0), #Contínuo
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0), #Contínuo
            "gamma": trial.suggest_float("gamma", 0.0, 0.5), #Contínuo
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0) #Contínuo
        } 

        model = build_xgb_model(params, random_state=random_state) 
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
        raise RuntimeError("A otimização do XGBoost não produziu um modelo válido.") 

    return best_model, study.best_params