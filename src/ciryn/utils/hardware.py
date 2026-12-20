"""Diagnóstico y control responsable de hardware en tiempo de ejecución (Regla 10)."""

from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch


@dataclass(frozen=True)
class HardwareSnapshot:
    """Instantánea verificable del entorno real de ejecución."""

    python_version: str
    os_platform: str
    architecture: str
    torch_version: str
    cuda_available: bool
    gpus: list[str]
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    torch_num_threads: int
    ram_total_gb: float
    ram_available_gb: float
    process_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serializa la instantánea a diccionario JSON-compatible."""
        return asdict(self)


def configure_cpu_threads(num_threads: int) -> int:
    """Configura el número de hilos intra-op de PyTorch CPU dentro de límites seguros."""
    if num_threads < 1:
        raise ValueError(f"num_threads debe ser >= 1, se recibió: {num_threads}")
    logical = psutil.cpu_count(logical=True) or 1
    bounded = min(num_threads, logical)
    torch.set_num_threads(bounded)
    return torch.get_num_threads()


def collect_hardware_snapshot() -> HardwareSnapshot:
    """Recopila métricas reales de sistema y memoria del proceso actual."""
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    return HardwareSnapshot(
        python_version=sys.version.split()[0],
        os_platform=platform.platform(),
        architecture=platform.machine(),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        torch_num_threads=torch.get_num_threads(),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        process_rss_mb=round(rss_mb, 2),
    )
