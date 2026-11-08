#best_model, best_params = optimize_dt(X_train, y_train, X_val, y_val)
#test_probs = best_model.predict_proba(X_test)[:, 1]
#test_score = average_precision_score(y_test, test_probs)

import time

from src.utils.profiling import ResourceProfiler

profiler = ResourceProfiler()

for i in range(5):
    profiler.start()
    # Simulate some work here
    time.sleep(10)  # Replace with actual code to profile
    results = profiler.stop()
    print(f"Run {i+1}: {results}")