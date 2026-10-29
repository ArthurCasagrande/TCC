import time
import tracemalloc

def profile_execution(func):
    """Decorator para medir tempo de execução e pico de memória RAM."""
    def wrapper(*args, **kwargs):
        tracemalloc.start()
        start_time = time.time()
        
        result = func(*args, **kwargs)
        
        elapsed_time = time.time() - start_time
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        print(f"[{func.__name__}] Tempo: {elapsed_time:.4f}s | Pico RAM: {peak / 10**6:.2f} MB")
        return result, {"time_sec": elapsed_time, "peak_ram_mb": peak / 10**6}
    return wrapper