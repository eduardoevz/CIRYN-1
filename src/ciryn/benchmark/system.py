"""Eje A del benchmark: velocidad y memoria del modelo, sin mezclar la calidad.

Mide con un texto sintético fijo y generación voraz, para que el resultado dependa solo del
modelo y del equipo. Descarta unas vueltas de calentamiento, porque las primeras incluyen
trabajo que no se repite, y resume muchas repeticiones con mediana y percentil 95.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import psutil
import torch
from pydantic import BaseModel, ConfigDict, Field

_WARMUP_TOKENS = 8

# Por encima de esta carga, otros programas le quitan velocidad al modelo.
BUSY_CPU_PCT = 20.0


class SystemSpec(BaseModel):
    """Condiciones de la medición, iguales para todos los modelos."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: tuple[int, ...] = Field(default=(128, 384), min_length=1)
    new_tokens: int = Field(default=64, ge=2)
    warmup_runs: int = Field(default=3, ge=1)
    trials: int = Field(default=10, ge=5)


class TimedModel(Protocol):
    """Lo que hace falta para medir la velocidad de un modelo."""

    @property
    def max_context(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    def step_times(self, prompt_tokens: int, new_tokens: int) -> list[float]:
        """Milisegundos hasta el primer token y entre cada token siguiente."""
        ...


def _stats(values: Sequence[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(data, 50)), 3),
        "p95": round(float(np.percentile(data, 95)), 3),
        "mean": round(float(data.mean()), 3),
        "std": round(float(data.std(ddof=1)), 3) if len(data) > 1 else 0.0,
    }


def peak_ram_mb() -> float:
    """Máximo de RAM que usó el proceso, incluida la carga del modelo."""
    if sys.platform == "win32":
        peak = float(psutil.Process().memory_info().peak_wset)
    else:
        import resource

        unit = 1 if sys.platform == "darwin" else 1024
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)
    return round(peak / 1024**2, 1)


def describe_hardware(device: torch.device) -> dict[str, Any]:
    """Equipo y versiones: dos mediciones solo se comparan si todo esto coincide."""
    on_gpu = device.type == "cuda"
    return {
        "device": torch.cuda.get_device_name(device) if on_gpu else platform.processor(),
        "device_type": device.type,
        "threads": torch.get_num_threads(),
        "system": platform.system(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if on_gpu else None,
    }


def measure_system(model: TimedModel, spec: SystemSpec) -> dict[str, Any]:
    """Mide primer token, tiempo por token, velocidad y memoria para cada largo de entrada."""
    on_gpu = model.device.type == "cuda"
    cpu_load = psutil.cpu_percent(interval=0.5)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(model.device)
    runs: list[dict[str, Any]] = []
    for prompt_tokens in spec.prompt_tokens:
        if prompt_tokens + spec.new_tokens > model.max_context:
            runs.append({"prompt_tokens": prompt_tokens, "skipped": "no entra en el contexto"})
            continue
        for _ in range(spec.warmup_runs):
            model.step_times(prompt_tokens, min(_WARMUP_TOKENS, spec.new_tokens))
        trials = [
            model.step_times(prompt_tokens, spec.new_tokens) for _ in range(spec.trials)
        ]
        runs.append(
            {
                "prompt_tokens": prompt_tokens,
                "ttft_ms": _stats([t[0] for t in trials]),
                # Cada token cuenta por separado: promediar por vuelta taparía los lentos.
                "tpot_ms": _stats([gap for t in trials for gap in t[1:]]),
                "tokens_per_sec": _stats([1000.0 * len(t[1:]) / sum(t[1:]) for t in trials]),
            }
        )
    return {
        "settings": spec.model_dump(mode="json"),
        "hardware": describe_hardware(model.device),
        "cpu_load_before_pct": cpu_load,
        "runs": runs,
        "memory": {
            "ram_peak_mb": peak_ram_mb(),
            # `allocated` es lo que ocupan los tensores; `reserved`, lo que retiene PyTorch.
            "vram_allocated_mb": (
                round(torch.cuda.max_memory_allocated(model.device) / 1024**2, 1)
                if on_gpu
                else None
            ),
            "vram_reserved_mb": (
                round(torch.cuda.max_memory_reserved(model.device) / 1024**2, 1)
                if on_gpu
                else None
            ),
        },
    }


def compare_system(
    baseline: dict[str, Any] | None, candidate: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Compara dos mediciones hechas en el mismo equipo y con las mismas condiciones."""
    if baseline is None or candidate is None:
        return None
    changed = [k for k in ("hardware", "settings") if baseline[k] != candidate[k]]
    if changed:
        return {"comparable": False, "changed": changed}
    rows = []
    for a, b in zip(baseline["runs"], candidate["runs"], strict=True):
        if "skipped" in a or "skipped" in b:
            continue
        rows.append(
            {
                "prompt_tokens": a["prompt_tokens"],
                "tokens_per_sec": [a["tokens_per_sec"]["p50"], b["tokens_per_sec"]["p50"]],
                "ttft_ms": [a["ttft_ms"]["p50"], b["ttft_ms"]["p50"]],
                "tpot_p95_ms": [a["tpot_ms"]["p95"], b["tpot_ms"]["p95"]],
            }
        )
    return {
        "comparable": True,
        "busy": any(r["cpu_load_before_pct"] > BUSY_CPU_PCT for r in (baseline, candidate)),
        "runs": rows,
        "ram_peak_mb": [baseline["memory"]["ram_peak_mb"], candidate["memory"]["ram_peak_mb"]],
    }
