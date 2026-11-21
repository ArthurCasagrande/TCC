import os
import threading
import time
from collections.abc import Callable
from typing import Any

import psutil
import torch


class ResourceProfiler:
    """Mede duração, pico de RSS do processo e memória CUDA alocada."""

    def __init__(self, ram_sample_interval_sec: float = 0.01):
        if ram_sample_interval_sec <= 0:
            raise ValueError("O intervalo de amostragem de RAM deve ser positivo.")

        self.process = psutil.Process(os.getpid())
        self.ram_sample_interval_sec = ram_sample_interval_sec
        self._active = False
        self._ram_peak_bytes = 0
        self._ram_baseline_bytes = 0
        self._ram_stop_event = threading.Event()
        self._ram_thread: threading.Thread | None = None
        self._start_time = 0.0
        self._cuda_devices: list[int] = []
        self._vram_baseline_bytes: dict[int, int] = {}

    def _sample_ram(self) -> None:
        while not self._ram_stop_event.wait(self.ram_sample_interval_sec):
            current_bytes = self.process.memory_info().rss
            self._ram_peak_bytes = max(self._ram_peak_bytes, current_bytes)

    def start(self) -> None:
        """Inicia uma medição; chamadas aninhadas não são permitidas."""
        if self._active:
            raise RuntimeError("Já existe uma medição de recursos em andamento.")

        self._cuda_devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        for device in self._cuda_devices:
            torch.cuda.synchronize(device)

        self._ram_baseline_bytes = self.process.memory_info().rss
        self._ram_peak_bytes = self._ram_baseline_bytes
        self._vram_baseline_bytes = {}
        for device in self._cuda_devices:
            self._vram_baseline_bytes[device] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)

        self._ram_stop_event.clear()
        self._ram_thread = threading.Thread(target=self._sample_ram, daemon=True)
        self._ram_thread.start()
        self._start_time = time.perf_counter()
        self._active = True

    def stop(self, n_samples: int | None = None) -> dict[str, Any]:
        """Finaliza a medição e, opcionalmente, calcula latência por mil amostras."""
        if not self._active:
            raise RuntimeError("Não há medição de recursos em andamento.")
        if n_samples is not None and n_samples <= 0:
            raise ValueError("n_samples deve ser um inteiro positivo.")

        try:
            for device in self._cuda_devices:
                torch.cuda.synchronize(device)
            elapsed_seconds = time.perf_counter() - self._start_time

            self._ram_stop_event.set()
            if self._ram_thread is not None:
                self._ram_thread.join()
            self._ram_peak_bytes = max(
                self._ram_peak_bytes, self.process.memory_info().rss
            )

            vram_peak_by_device_mb = {
                device: torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                for device in self._cuda_devices
            }
            vram_peak_delta_by_device_mb = {
                device: max(
                    0.0,
                    vram_peak_by_device_mb[device]
                    - self._vram_baseline_bytes[device] / (1024 * 1024),
                )
                for device in self._cuda_devices
            }

            result: dict[str, Any] = {
                "elapsed_time_sec": elapsed_seconds,
                "ram_peak_mb": self._ram_peak_bytes / (1024 * 1024),
                "ram_baseline_mb": self._ram_baseline_bytes / (1024 * 1024),
                "ram_peak_delta_mb": max(
                    0.0,
                    (self._ram_peak_bytes - self._ram_baseline_bytes) / (1024 * 1024),
                ),
                "vram_peak_mb": max(vram_peak_by_device_mb.values(), default=0.0),
                "vram_peak_delta_mb": max(
                    vram_peak_delta_by_device_mb.values(), default=0.0
                ),
                "vram_peak_by_device_mb": vram_peak_by_device_mb,
            }
            if n_samples is not None:
                result["infer_time_1k_ms"] = elapsed_seconds * 1_000_000 / n_samples
            return result
        finally:
            self._ram_stop_event.set()
            if self._ram_thread is not None:
                self._ram_thread.join()
            self._active = False

    def measure_inference(
        self,
        predict_fn: Callable[[Any], Any],
        X_test: Any,
        n_samples: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Executa inferência e retorna as previsões e as métricas de recursos."""
        if n_samples is None:
            if hasattr(X_test, "dataset"):
                n_samples = len(X_test.dataset)
            elif hasattr(X_test, "num_graphs"):
                n_samples = X_test.num_graphs
            else:
                try:
                    n_samples = len(X_test)
                except TypeError as exc:
                    raise ValueError(
                        "Não foi possível determinar o número de amostras; "
                        "informe n_samples."
                    ) from exc

        if n_samples <= 0:
            raise ValueError("A inferência requer pelo menos uma amostra.")

        self.start()
        try:
            predictions = predict_fn(X_test)
        except Exception:
            self.stop()
            raise

        return predictions, self.stop(n_samples=n_samples)
