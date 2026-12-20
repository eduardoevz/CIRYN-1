"""Pruebas del entorno (Windows, Linux y macOS; CPU o CUDA) y protecciones Git."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ciryn.utils import collect_hardware_snapshot, configure_cpu_threads, set_global_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_python_version_is_supported() -> None:
    assert sys.version_info >= (3, 11)


def test_pytorch_cpu_fp32_matmul_and_threads() -> None:
    active = configure_cpu_threads(4)
    assert active >= 1
    assert active <= 4

    set_global_seed(42)
    x = torch.randn(32, 64, dtype=torch.float32)
    w = torch.randn(64, 32, dtype=torch.float32)
    out = x @ w
    assert out.shape == (32, 32)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_global_seed_is_deterministic() -> None:
    set_global_seed(1234)
    t1 = torch.randn(8, 8)
    set_global_seed(1234)
    t2 = torch.randn(8, 8)
    assert torch.equal(t1, t2)


def test_hardware_snapshot_reports_valid_metrics() -> None:
    snap = collect_hardware_snapshot()
    assert snap.ram_total_gb > 0
    assert snap.ram_available_gb > 0
    assert snap.process_rss_mb > 0
    assert snap.torch_num_threads >= 1


@pytest.mark.parametrize(
    "ignored_path",
    [
        ".env",
        ".env.production",
        "frontend/.env.local",
        "kaggle.json",
        ".kaggle/kaggle.json",
        "hf_token.txt",
        "rclone.conf",
        ".venv/Scripts/python.exe",
        "auth_token.json",
        "data/tokenized/train.bin",
        "checkpoints/step_100/model.safetensors",
        "checkpoints/step_100/trainer_state.pt",
        "data/rag/ciryn_kb_v1.sqlite",
        "custom_local.db",
        "logs/train.log",
        "frontend/node_modules/pkg/index.js",
    ],
)
def test_gitignore_blocks_sensitive_and_heavy_paths(ignored_path: str) -> None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", ignored_path],
        cwd=REPO_ROOT,
        check=False,
    )
    assert result.returncode == 0, f"Ruta crítica no ignorada por .gitignore: {ignored_path}"


def test_gitignore_allows_frozen_tokenizer_artifacts() -> None:
    for allowed in (
        ".env.example",
        "frontend/.env.local.example",
        "artifacts/tokenizer/ciryn_tok_v1/tokenizer.json",
        "artifacts/tokenizer/ciryn_tok_v1/tokenizer_meta.json",
        "src/ciryn/data/pack.py",
        "configs/data/pretrain_v1.yaml",
        "src/ciryn/training/trainer.py",
        "configs/train/smoke_micro.yaml",
        "configs/train/pretrain_small_v1.yaml",
        "control_entrenamiento/INICIAR_ENTRENAMIENTO_FASE06.bat",
        "control_entrenamiento/DETENER_ENTRENAMIENTO_FASE06.bat",
        "control_entrenamiento/VER_PROGRESO_FASE06.bat",
        "configs/eval/base_eval.yaml",
        "src/ciryn/evaluation/perplexity.py",
        "configs/sft/sft_small_v1.yaml",
        "configs/eval/chat_eval_v1.yaml",
        "data_curated/ciryn_identity_es_en.jsonl",
        "src/ciryn/data/sft_dataset.py",
        "src/ciryn/training/sft_trainer.py",
    ):
        result = subprocess.run(
            ["git", "check-ignore", "-q", allowed],
            cwd=REPO_ROOT,
            check=False,
        )
        assert result.returncode != 0, f"El archivo oficial {allowed} no debe ser ignorado."
