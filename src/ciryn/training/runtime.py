"""Dispositivo, precisión y comunicación entre procesos del entrenador (ADR-012)."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ciryn.config.schema import HardwareConfig

_MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class TrainingRuntime:
    """Entorno de un proceso de entrenamiento. Por defecto: un solo proceso en CPU FP32."""

    device: torch.device = torch.device("cpu")
    use_fp16: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @classmethod
    def from_config(
        cls, hw_cfg: HardwareConfig, env: Mapping[str, str] | None = None
    ) -> TrainingRuntime:
        """Elige el dispositivo y, si `torchrun` lanzó varios procesos, los conecta."""
        env = os.environ if env is None else env
        world_size = int(env.get("WORLD_SIZE", "1"))
        local_rank = int(env.get("LOCAL_RANK", "0"))
        if hw_cfg.ddp_enabled and world_size == 1:
            raise RuntimeError(
                "ddp_enabled=true requiere varios procesos: lanza el entrenamiento con "
                "'torchrun --standalone --nproc_per_node=2'."
            )
        if world_size > 1 and not hw_cfg.ddp_enabled:
            raise RuntimeError(f"Hay {world_size} procesos, pero la configuración no activa DDP.")

        use_cuda = hw_cfg.device == "cuda" or (
            hw_cfg.device == "auto" and torch.cuda.is_available()
        )
        if use_cuda:
            if torch.cuda.device_count() <= local_rank:
                raise RuntimeError(
                    f"El proceso {local_rank} necesita su propia GPU y hay "
                    f"{torch.cuda.device_count()} disponibles."
                )
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        if world_size > 1:
            dist.init_process_group("nccl" if use_cuda else "gloo")
        return cls(
            device=device,
            use_fp16=use_cuda and hw_cfg.dtype == "float16",
            rank=int(env.get("RANK", "0")),
            local_rank=local_rank,
            world_size=world_size,
        )

    @property
    def is_main(self) -> bool:
        """Solo este proceso escribe checkpoints, métricas y resúmenes."""
        return self.rank == 0

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    def autocast(self) -> AbstractContextManager[Any]:
        """Contexto FP16, o ninguno en FP32."""
        if not self.use_fp16:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=torch.float16)

    def sum(self, *values: float) -> list[float]:
        """Suma cada valor entre todos los procesos."""
        if not self.is_distributed:
            return list(values)
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor)
        return [float(v) for v in tensor.tolist()]

    def mean(self, value: float) -> float:
        """Promedia un valor entre todos los procesos."""
        return self.sum(value)[0] / self.world_size if self.is_distributed else value

    def gather(self, value: Any) -> list[Any]:
        """Reúne un objeto de cada proceso, en orden de `rank`."""
        if not self.is_distributed:
            return [value]
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, value)
        return gathered

    def barrier(self) -> None:
        """Espera a que todos los procesos lleguen a este punto."""
        if self.is_distributed:
            dist.barrier(device_ids=[self.local_rank] if self.is_cuda else None)

    def cuda_rng_states(self) -> list[torch.Tensor] | None:
        """Estado aleatorio de la GPU de cada proceso, o `None` en CPU."""
        return self.gather(torch.cuda.get_rng_state(self.device)) if self.is_cuda else None

    def vram_mb(self) -> dict[str, float]:
        """Memoria de la GPU de este proceso en MiB; vacío en CPU."""
        if not self.is_cuda:
            return {}
        return {
            "vram_allocated_mb": round(torch.cuda.memory_allocated(self.device) / _MIB, 2),
            "vram_max_allocated_mb": round(torch.cuda.max_memory_allocated(self.device) / _MIB, 2),
            "vram_reserved_mb": round(torch.cuda.memory_reserved(self.device) / _MIB, 2),
            "vram_max_reserved_mb": round(torch.cuda.max_memory_reserved(self.device) / _MIB, 2),
        }

    def close(self) -> None:
        """Cierra la comunicación entre procesos."""
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()
