"""Pruebas unitarias de carga, validación y contratos matemáticos de `ciryn.config`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ciryn.config import ModelConfig, TrainConfig, load_env_file, load_project_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_base_and_small_profile_exact_parameters() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / "configs" / "model" / "small_10m.yaml",),
        env={},
        resolve_root=REPO_ROOT,
    )
    assert cfg.project.name == "CIRYN-1"
    assert cfg.hardware.device == "cpu"
    assert cfg.hardware.dtype == "float32"
    assert cfg.model is not None
    assert cfg.model.name == "CIRYN-1-Small"
    assert cfg.model.head_dim == 64
    assert cfg.model.expected_parameters() == 10_621_184
    assert cfg.paths.data_dir == (REPO_ROOT / "data").resolve()


def test_load_micro_profile_exact_parameters() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / "configs" / "model" / "micro_7m.yaml",),
        env={},
    )
    assert cfg.model is not None
    assert cfg.model.name == "CIRYN-1-Micro"
    assert cfg.model.expected_parameters() == 7_407_872


def test_env_overrides_take_precedence(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CIRYN_CPU_THREADS=3\nCIRYN_DATA_DIR=D:/ciryn_data\nCIRYN_BACKUP_FOLDER=CustomBackups\n",
        encoding="utf-8",
    )
    parsed = load_env_file(env_file)
    assert parsed["CIRYN_CPU_THREADS"] == "3"

    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        env_file=env_file,
        env={"CIRYN_CPU_THREADS": "2"},
    )
    assert cfg.hardware.num_threads == 2
    assert cfg.paths.data_dir == Path("D:/ciryn_data")
    assert cfg.backup.folder_name == "CustomBackups"


def test_invalid_model_dimensions_raise_validation_error() -> None:
    with pytest.raises(ValidationError, match="divisible entre n_heads"):
        ModelConfig(
            name="bad-heads",
            vocab_size=16384,
            n_layers=4,
            d_model=250,
            n_heads=4,
            n_kv_heads=4,
            d_ff=704,
            max_seq_len=256,
        )

    with pytest.raises(ValidationError, match="múltiplo entero"):
        ModelConfig(
            name="bad-gqa",
            vocab_size=16384,
            n_layers=4,
            d_model=256,
            n_heads=4,
            n_kv_heads=3,
            d_ff=704,
            max_seq_len=256,
        )

    with pytest.raises(ValidationError, match="par para aplicar RoPE"):
        ModelConfig(
            name="bad-rope",
            vocab_size=16384,
            n_layers=4,
            d_model=100,
            n_heads=4,
            n_kv_heads=4,
            d_ff=256,
            max_seq_len=256,
        )

    with pytest.raises(ValidationError):
        ModelConfig(
            name="bad-vocab-uint16",
            vocab_size=70000,
            n_layers=4,
            d_model=256,
            n_heads=4,
            n_kv_heads=4,
            d_ff=704,
            max_seq_len=256,
        )


def test_config_is_frozen_immutable() -> None:
    cfg = load_project_config(REPO_ROOT / "configs" / "base.yaml", env={})
    with pytest.raises(ValidationError):
        cfg.hardware.num_threads = 8  # type: ignore[misc]


def test_load_training_profiles_and_cross_validation() -> None:
    smoke = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "micro_7m.yaml",
            REPO_ROOT / "configs" / "train" / "smoke_micro.yaml",
        ),
        env={},
    )
    assert smoke.model is not None and smoke.training is not None
    assert smoke.training.tokens_per_step == 8_192
    assert smoke.training.total_planned_tokens == 5_005_312

    bench = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "train" / "bench_small.yaml",
        ),
        env={},
    )
    assert bench.model is not None and bench.training is not None
    assert bench.training.tokens_per_step == 32_768

    pretrain = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "train" / "pretrain_small_v1.yaml",
        ),
        env={},
    )
    assert pretrain.model is not None and pretrain.training is not None
    assert pretrain.training.seq_len == 512
    assert pretrain.training.tokens_per_step == 32_768
    assert pretrain.training.total_planned_tokens == 212_008_960
    assert pretrain.training.milestone_steps == (1526, 3052, 4578, 6470)

    ev_cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "eval" / "base_eval.yaml",
        ),
        env={},
    )
    assert ev_cfg.evaluation is not None
    assert len(ev_cfg.evaluation.prompts_es) == 10
    assert len(ev_cfg.evaluation.prompts_en) == 10
    assert ev_cfg.evaluation.eval_blocks_per_lang == 512

    with pytest.raises(ValidationError, match="lr_min"):
        TrainConfig(lr_max=1.0e-4, lr_min=5.0e-4)

    with pytest.raises(ValidationError, match="training.seq_len"):
        load_project_config(
            REPO_ROOT / "configs" / "base.yaml",
            override_paths=(
                REPO_ROOT / "configs" / "model" / "micro_7m.yaml",
                REPO_ROOT / "configs" / "train" / "bench_small.yaml",
            ),
            env={},
        )
