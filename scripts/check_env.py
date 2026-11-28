"""Diagnóstico reproducible del entorno de ejecución local para CIRYN-1 (Fase 01)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from ciryn.config import load_project_config
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def main() -> int:
    """Verifica Python 3.11, configuración YAML, PyTorch CPU FP32 y recursos reales."""
    repo_root = Path(__file__).resolve().parent.parent
    logger = configure_logging(name="ciryn.check_env")

    if sys.version_info[:2] != (3, 11):
        logger.error("Se requiere Python 3.11.x; detectado: %s", sys.version.split()[0])
        return 1

    config = load_project_config(
        repo_root / "configs" / "base.yaml",
        override_paths=(repo_root / "configs" / "model" / "small_10m.yaml",),
        env_file=repo_root / ".env",
        resolve_root=repo_root,
    )

    set_global_seed(config.project.seed)
    active_threads = configure_cpu_threads(config.hardware.num_threads)

    # Smoke check real FP32 en CPU (256x1024 @ 1024x256, representativo de bloques Small)
    a = torch.randn(512, 256, dtype=torch.float32)
    b = torch.randn(256, 704, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not torch.isfinite(c).all():
        logger.error("El cálculo FP32 en CPU devolvió valores no finitos.")
        return 1

    snapshot = collect_hardware_snapshot()
    report = {
        "status": "ok",
        "repo_root": str(repo_root),
        "model_profile": config.model.name if config.model else None,
        "expected_parameters": config.model.expected_parameters() if config.model else None,
        "active_threads": active_threads,
        "matmul_20x_fp32_ms": round(elapsed_ms, 2),
        "hardware": snapshot.to_dict(),
        "torch_config_summary": [
            line.strip()
            for line in torch.__config__.show().splitlines()
            if any(k in line for k in ("MKL", "MKLDNN", "OPENMP", "AVX"))
        ][:6],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
