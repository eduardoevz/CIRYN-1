"""Pruebas de la exportación de un checkpoint a release (`ciryn.training.release`, Fase 19)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ciryn.config import ModelConfig
from ciryn.model import CIRYNTransformer
from ciryn.training import TrainingState, compute_file_sha256, save_training_checkpoint
from ciryn.training.release import (
    export_release,
    parse_release_name,
    read_safetensors_header,
    verify_release,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
EXP_ID = "EXP-99-TEST-001"
RELEASE = "CIRYN-1-TestTiny-v0.0.1-pretrain"


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        name="CIRYN-1-TestTiny",
        vocab_size=16384,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
    )


def _make_checkpoint(root: Path, *, step: int = 12) -> Path:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = CIRYNTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.randint(0, cfg.vocab_size, (1, 8))).logits.mean()
    loss.backward()
    optimizer.step()  # para que trainer_state.pt tenga momentos de AdamW reales
    info = save_training_checkpoint(
        root,
        model=model,
        optimizer=optimizer,
        sampler_rng=np.random.default_rng(0),
        state=TrainingState(
            global_step=step,
            tokens_seen=step * 64,
            best_val_loss=5.0,
            experiment_id=EXP_ID,
            elapsed_train_seconds=1.0,
        ),
        config_resolved={"model": cfg.model_dump(mode="json"), "training": {"seq_len": 64}},
    )
    return info.path


def _make_experiment(root: Path, *, dirty: bool = False, exp_id: str = EXP_ID) -> Path:
    exp = root / exp_id
    exp.mkdir(parents=True)
    summary = {
        "experiment_id": exp_id,
        "git_commit": "abc1234",
        "global_step": 12,
        "tokens_seen": 768,
        "device": "cpu",
        "dtype": "float32",
        "world_size": 1,
        "cumulative_train_seconds": 7200.0,
        "avg_tokens_per_sec": 100.0,
        "skipped_steps": 0,
        "last_train_loss": 4.5,
        "last_eval": {"val_es_loss": 4.6, "val_en_loss": 4.7},
    }
    (exp / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (exp / "metadata.json").write_text(
        json.dumps({"experiment_id": exp_id, "git_commit": "abc1234", "git_dirty": dirty}),
        encoding="utf-8",
    )
    return exp


def test_release_name_follows_rule_17() -> None:
    name = parse_release_name("CIRYN-1-Base-50M-v0.2.0-pretrain")
    assert (name.variant, name.version, name.stage) == ("Base-50M", "0.2.0", "pretrain")
    for bad in ("CIRYN-1-Base-50M-v0.2", "CIRYN-1-Base-50M-v0.2.0", "ciryn-1-small-v1.0.0-beta"):
        with pytest.raises(ValueError, match="Regla 17"):
            parse_release_name(bad)


def test_export_keeps_exact_weights_and_drops_trainer_state(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    exp = _make_experiment(tmp_path / "exps")
    src_checks = json.loads((ckpt / "checksums.json").read_text(encoding="utf-8"))

    release, manifest = export_release(
        ckpt,
        tmp_path / "releases",
        RELEASE,
        tokenizer_dir=TOK_DIR,
        experiment_dir=exp,
        dataset={"version": "dataset_test", "train_tokens_available": 1000},
    )

    assert sorted(p.name for p in release.iterdir()) == [
        "checksums.json",
        "config_resolved.json",
        "manifest.json",
        "model.safetensors",
    ]
    # Pesos y configuración copiados byte a byte: misma huella que el checkpoint.
    assert compute_file_sha256(release / "model.safetensors") == src_checks["model.safetensors"]
    assert (release / "config_resolved.json").read_bytes() == (
        ckpt / "config_resolved.json"
    ).read_bytes()
    checks = json.loads((release / "checksums.json").read_text(encoding="utf-8"))
    assert set(checks) == {"model.safetensors", "config_resolved.json", "manifest.json"}
    for fname, sha in checks.items():
        assert compute_file_sha256(release / fname) == sha
    for fname in ("manifest.json", "checksums.json"):
        assert b"\r\n" not in (release / fname).read_bytes()

    on_disk = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert manifest["release_version"] == RELEASE
    assert manifest["stage"] == "pretrain"
    assert manifest["parameters"] == _tiny_cfg().expected_parameters()
    assert manifest["experiment_id"] == EXP_ID
    assert manifest["git_dirty"] is False
    assert manifest["training_summary"]["cumulative_train_hours"] == 2.0
    assert manifest["parent_checkpoint"]["checkpoint"] == ckpt.name
    assert manifest["parent_checkpoint"]["global_step"] == 12
    assert manifest["parent_checkpoint"]["checksums"] == dict(sorted(src_checks.items()))
    assert manifest["tokenizer"]["tokenizer_json_sha256"]
    assert manifest["artifacts"]["model_safetensors_sha256"] == src_checks["model.safetensors"]
    assert manifest["dataset"]["version"] == "dataset_test"
    assert not list((tmp_path / "releases").glob(".*.tmp.*"))


def test_export_refuses_to_overwrite_existing_release(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    releases = tmp_path / "releases"
    export_release(ckpt, releases, RELEASE, tokenizer_dir=TOK_DIR)
    before = compute_file_sha256(releases / RELEASE / "manifest.json")
    with pytest.raises(FileExistsError, match="no se sobrescribe"):
        export_release(ckpt, releases, RELEASE, tokenizer_dir=TOK_DIR)
    assert compute_file_sha256(releases / RELEASE / "manifest.json") == before


def test_export_rejects_corrupted_checkpoint(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    data = bytearray((ckpt / "model.safetensors").read_bytes())
    data[-1] ^= 0xFF
    (ckpt / "model.safetensors").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="Corrupción"):
        export_release(ckpt, tmp_path / "releases", RELEASE, tokenizer_dir=TOK_DIR)
    assert not (tmp_path / "releases" / RELEASE).exists()


def test_export_rejects_dirty_or_mismatched_experiment(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    dirty = _make_experiment(tmp_path / "dirty", dirty=True)
    with pytest.raises(ValueError, match="git_dirty"):
        export_release(ckpt, tmp_path / "r1", RELEASE, tokenizer_dir=TOK_DIR, experiment_dir=dirty)
    other = _make_experiment(tmp_path / "other", exp_id="EXP-99-OTRO-001")
    with pytest.raises(ValueError, match="EXP-99-OTRO-001"):
        export_release(ckpt, tmp_path / "r2", RELEASE, tokenizer_dir=TOK_DIR, experiment_dir=other)


def test_export_rejects_weights_of_another_model(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    config = json.loads((ckpt / "config_resolved.json").read_text(encoding="utf-8"))
    config["model"]["n_layers"] = 3  # el archivo trae 2 capas
    text = json.dumps(config, indent=2, sort_keys=True)
    (ckpt / "config_resolved.json").write_text(text, encoding="utf-8", newline="\n")
    checks = json.loads((ckpt / "checksums.json").read_text(encoding="utf-8"))
    checks["config_resolved.json"] = compute_file_sha256(ckpt / "config_resolved.json")
    (ckpt / "checksums.json").write_text(json.dumps(checks), encoding="utf-8")
    with pytest.raises(ValueError, match="parámetros"):
        export_release(ckpt, tmp_path / "releases", RELEASE, tokenizer_dir=TOK_DIR)


def test_header_reader_and_verify_release_on_cpu(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    release, _ = export_release(ckpt, tmp_path / "releases", RELEASE, tokenizer_dir=TOK_DIR)
    tensors, meta = read_safetensors_header(release / "model.safetensors")
    assert meta["experiment_id"] == EXP_ID
    assert "lm_head.weight" not in tensors  # weight tying: sin tensor duplicado

    report = verify_release(release, TOK_DIR, device="cpu", greedy_tokens=4, num_threads=2)
    assert report["all_finite"] is True
    assert report["release_version"] == RELEASE
    assert report["device"] == "cpu"
    assert len(report["prompts"]) == 2
    assert all(p["logits_finite"] for p in report["prompts"])


def test_verify_release_detects_tampered_weights(tmp_path: Path) -> None:
    ckpt = _make_checkpoint(tmp_path / "ckpts")
    release, _ = export_release(ckpt, tmp_path / "releases", RELEASE, tokenizer_dir=TOK_DIR)
    data = bytearray((release / "model.safetensors").read_bytes())
    data[-1] ^= 0xFF
    (release / "model.safetensors").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="Corrupción"):
        verify_release(release, TOK_DIR, device="cpu", num_threads=2)
