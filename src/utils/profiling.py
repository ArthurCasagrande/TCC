import os 
import psutil 
import time 
import torch 

class ResourceProfiler: 
    """Monitora tempo de execução, pico de memória RAM e VRAM (GPU).""" 
    
    def __init__(self): 
        self.process = psutil.Process(os.getpid()) 
        self.start_time = 0.0 
        self.end_time = 0.0 
        self.ram_peak_mb = 0.0 
        self.vram_peak_mb = 0.0 

    def start(self): 
        """Inicia a medição de tempo e reseta contadores de memória GPU.""" 
        if torch.cuda.is_available(): 
            torch.cuda.reset_peak_memory_stats() 
            torch.cuda.empty_cache() 

        self.ram_peak_mb = self.process.memory_info().rss / (1024 * 1024) 
        self.start_time = time.perf_counter()

    def stop(self): 
        """Finaliza a medição e calcula picos de recursos consumidos.""" 
        self.end_time = time.perf_counter() 
        elapsed_seconds = self.end_time - self.start_time 

        # Atualiza pico de RAM do processo Python 
        current_ram = self.process.memory_info().rss / (1024 * 1024) 
        self.ram_peak_mb = max(self.ram_peak_mb, current_ram) 

        # Captura pico de VRAM se GPU estiver ativa 
        if torch.cuda.is_available(): 
            self.vram_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) 
        else: 
            self.vram_peak_mb = 0.0 

        return { 
            'elapsed_time_sec': elapsed_seconds, 
            'ram_peak_mb': self.ram_peak_mb, 
            'vram_peak_mb': self.vram_peak_mb 
        }

    def measure_inference(self, predict_fn, X_test, n_samples): 
        """ Executa a inferência cronometrada e calcula o tempo normalizado por 1000 moléculas (em ms). """ 
        
        inf_start = time.perf_counter() 
        probs = predict_fn(X_test) 
        total_inf_sec = time.perf_counter() - inf_start 
        
        # Atualiza pico de RAM 
        current_ram = self.process.memory_info().rss / (1024 * 1024) 
        self.ram_peak_mb = max(self.ram_peak_mb, current_ram) 
        
        # Captura pico de VRAM na GPU 
        if torch.cuda.is_available(): 
            vram_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) 
        else: 
            vram_peak_mb = 0.0 
        
        # Cálculo do tempo normalizado: (Tempo total / N\_amostras) \* 1000 \* 1000 (s -> ms) 
        infer_time_1k_ms = (total_inf_sec / n_samples) * 1000.0 * 1000.0 
        
        return probs, {
            'infer_time_1k_ms': infer_time_1k_ms, 
            'ram_peak_mb': self.ram_peak_mb, 
            'vram_peak_mb': vram_peak_mb 
        }