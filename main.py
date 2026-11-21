# Exemplo pipeline xgboost
'''
profiler.start()
params = optimize_xgb(
    X_train, y_train, X_val, y_val,
    params_path=Path("results/hyperparameters/HIV_xgb.json"),
)
optuna_metrics = profiler.stop()

profiler.start()
model = train_xgb(
    X_train, y_train, params,
    X_val=X_val, y_val=y_val,
)
training_metrics = profiler.stop()

profiler.start()
test_probs = model.predict_proba(X_test)[:, 1]
inference_metrics = profiler.stop(n_samples=len(y_test))
'''