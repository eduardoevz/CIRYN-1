"""Pruebas del motor GPU (Fase 17) que se pueden ejecutar en CPU: FP16, DDP, datos y reanudación."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from ciryn.config import HardwareConfig, ModelConfig, TrainConfig, load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.training import (
    CIRYNTrainer,
    EpochWindowSampler,
    ExperimentTracker,
    MemmapDataset,
    TrainingRuntime,
    resolve_checkpoint_path,
)
from ciryn.utils import set_global_seed

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL = {
    "name": "CIRYN-Tiny-GPU-Test",
    "vocab_size": 256,
    "n_layers": 2,
    "d_model": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 128,
    "max_seq_len": 32,
}
TRAIN = {
    "seq_len": 16,
    "micro_batch_size": 2,
    "target_effective_batch_tokens": 128,
    "sampler_mode": "sequential_epoch",
    "max_steps": 4,
    "warmup_steps": 2,
    "log_interval": 1,
    "eval_interval": 4,
    "eval_batches": 3,
    "checkpoint_interval": 100,
    "keep_last_k": 2,
}
FP16_ON_CPU = TrainingRuntime(use_fp16=True)  # mismo camino que la T4, emulado en CPU


def _write_data(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for name, size in (("train", 16 * 21 + 1), ("val_es", 400), ("val_en", 400)):
        rng.integers(0, 256, size=size, dtype=np.uint16).tofile(folder / f"{name}.bin")
    return folder


def _trainer(
    data: Path, out: Path, *, runtime: TrainingRuntime, seed: int = 42, **overrides: Any
) -> CIRYNTrainer:
    set_global_seed(seed)
    options = {**TRAIN, "diagnostic_max_new_tokens": 0, **overrides}
    return CIRYNTrainer(
        model=CIRYNTransformer(ModelConfig(**MODEL)),
        train_cfg=TrainConfig(**options),
        hw_cfg=HardwareConfig(num_threads=2, max_ram_gb=8.0),
        train_ds=MemmapDataset(data / "train.bin", seq_len=16),
        val_es_ds=MemmapDataset(data / "val_es.bin", seq_len=16),
        val_en_ds=MemmapDataset(data / "val_en.bin", seq_len=16),
        checkpoint_root=out / "checkpoints",
        tracker=ExperimentTracker(out / "experiments", "GPU-TEST"),
        config_resolved={"test": True},
        seed=seed,
        runtime=runtime,
    )


def _weights(model: CIRYNTransformer) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _assert_same_weights(
    actual: CIRYNTransformer, expected: CIRYNTransformer, *, atol: float
) -> None:
    for a, b in zip(actual.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=atol)


def test_base_50m_profile_and_gpu_config() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs/base.yaml",
        override_paths=(
            REPO_ROOT / "configs/model/base_50m.yaml",
            REPO_ROOT / "configs/train/pretrain_base_50m_gpu.yaml",
        ),
        env={},
    )
    assert cfg.model is not None and cfg.training is not None
    assert cfg.model.expected_parameters() == 50_675_200
    assert cfg.model.expected_parameters() - cfg.model.vocab_size * cfg.model.d_model == 42_286_592
    assert cfg.training.seq_len == cfg.model.max_seq_len == 1024
    assert (cfg.hardware.device, cfg.hardware.dtype) == ("cuda", "float16")
    assert cfg.training.resolve_grad_accum_steps(world_size=2) == 2
    assert cfg.training.tokens_per_step == 65_536
    # Una pasada por el train real de dataset_v2 (acuerdo 6, aprobado por el equipo el 2026-12-23).
    train_tokens = 984_571_366
    assert cfg.training.max_steps == train_tokens // cfg.training.tokens_per_step == 15_023
    # Los mismos 15,023 pasos contados en ventanas, como lo comprueba el entrenador al arrancar.
    windows = (train_tokens - 1) // cfg.training.seq_len
    assert windows // (cfg.training.tokens_per_step // cfg.training.seq_len) == 15_023
    assert cfg.training.require_single_pass is True
    assert train_tokens - 65_536 < cfg.training.total_planned_tokens <= train_tokens
    assert cfg.training.warmup_steps == round(0.05 * cfg.training.max_steps) == 751
    # Evaluacion cada 250 pasos y rotacion cada 750 (confirmado el 2026-12-26).
    assert (cfg.training.eval_interval, cfg.training.checkpoint_interval) == (250, 750)
    assert cfg.training.keep_last_k == 2
    assert cfg.training.milestone_steps == (3750, 7500, 11250, 15023)
    assert (cfg.training.lr_max, cfg.training.lr_min) == (6.0e-4, 6.0e-5)
    with pytest.raises(ValueError, match="múltiplo"):
        cfg.training.resolve_grad_accum_steps(world_size=3)


def test_hardware_config_rejects_unsafe_precision_and_process_count() -> None:
    with pytest.raises(ValidationError, match="requiere device"):
        HardwareConfig(dtype="float16", use_grad_scaler=True)
    with pytest.raises(ValidationError, match="use_grad_scaler"):
        HardwareConfig(device="cuda", dtype="float16")
    with pytest.raises(RuntimeError, match="torchrun"):
        TrainingRuntime.from_config(HardwareConfig(ddp_enabled=True), env={})
    with pytest.raises(RuntimeError, match="no activa DDP"):
        TrainingRuntime.from_config(HardwareConfig(), env={"WORLD_SIZE": "2"})


@pytest.mark.parametrize(("num_windows", "world_size", "batch"), [(48, 2, 4), (101, 2, 3)])
def test_sampler_covers_each_epoch_once_without_overlap(
    num_windows: int, world_size: int, batch: int
) -> None:
    samplers = [
        EpochWindowSampler(num_windows, seed=9, rank=r, world_size=world_size)
        for r in range(world_size)
    ]
    stream: list[int] = []
    while len(stream) < 3 * num_windows:
        parts = [s.next_indices(batch) for s in samplers]
        stream.extend(int(i) for i in np.stack(parts, axis=1).reshape(-1))

    epochs = [stream[e * num_windows : (e + 1) * num_windows] for e in range(3)]
    for epoch in epochs:
        assert sorted(epoch) == list(range(num_windows))
    assert epochs[0] != epochs[1] != list(range(num_windows))


def test_sampler_state_resumes_even_with_other_world_size() -> None:
    reference = EpochWindowSampler(50, seed=3)
    reference.next_indices(64)
    state = json.loads(json.dumps(reference.state_dict()))
    assert state == {"epoch": 1, "cursor": 14, "permutation_seed": 3, "num_windows": 50}

    pair = [EpochWindowSampler(50, seed=777, rank=r, world_size=2) for r in range(2)]
    for sampler in pair:
        sampler.load_state_dict(state)
    resumed = np.stack([s.next_indices(4) for s in pair], axis=1).reshape(-1)
    assert resumed.tolist() == reference.next_indices(8).tolist()

    with pytest.raises(ValueError, match="otros datos"):
        EpochWindowSampler(51, seed=3).load_state_dict(state)


def test_windows_cover_corpus(tmp_path: Path) -> None:
    path = tmp_path / "tokens.bin"
    np.arange(16 * 5 + 1, dtype=np.uint16).tofile(path)
    with MemmapDataset(path, seq_len=16) as ds:
        assert ds.num_windows == 5
        x, y = ds.get_windows(np.arange(5))
    assert x.reshape(-1).tolist() == list(range(80))
    assert y.reshape(-1).tolist() == list(range(1, 81))


def test_fp16_unscales_before_clipping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _trainer(_write_data(tmp_path / "data"), tmp_path, runtime=FP16_ON_CPU)
    order: list[str] = []

    def record(target: Any, name: str) -> None:
        original = getattr(target, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            order.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, wrapper)

    record(trainer.scaler, "unscale_")
    record(torch.nn.utils, "clip_grad_norm_")
    record(trainer.scaler, "step")
    record(trainer.scaler, "update")
    _, grad_norm, skipped = trainer._optimization_step()

    assert order == ["unscale_", "clip_grad_norm_", "step", "update"]
    assert not skipped
    assert 0.0 < grad_norm < 100.0  # con la escala de 65,536 sin deshacer sería enorme


def test_single_pass_guard_rejects_wrong_dataset_and_logs_plan(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data = _write_data(tmp_path / "data")  # 21 ventanas de 16 tokens, 8 ventanas por paso
    with pytest.raises(ValueError, match="no es una pasada"):
        _trainer(data, tmp_path / "a", runtime=TrainingRuntime(), require_single_pass=True)

    trainer = _trainer(
        data, tmp_path / "b", runtime=TrainingRuntime(), require_single_pass=True,
        max_steps=2, warmup_steps=1, eval_interval=100,
    )
    assert trainer.one_pass_steps == 2
    with caplog.at_level("INFO", logger="ciryn.trainer"):
        summary = trainer.train(install_signal_handlers=False)
    assert summary["global_step"] == 2
    plan = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Plan |"))
    assert f"datos={data.resolve()}" in plan
    assert "max_steps=2 (una pasada: 2)" in plan

    with pytest.raises(ValidationError, match="sequential_epoch"):
        TrainConfig(**{**TRAIN, "sampler_mode": "random", "require_single_pass": True})


def test_fp16_overflow_skips_step_and_recovers(tmp_path: Path) -> None:
    trainer = _trainer(
        _write_data(tmp_path / "data"), tmp_path, runtime=FP16_ON_CPU, max_steps=15,
        eval_interval=100,
    )
    trainer.scaler.load_state_dict({**trainer.scaler.state_dict(), "scale": 2.0**40})
    before = _weights(trainer.model)
    _, _, skipped = trainer._optimization_step()
    assert skipped
    assert trainer.scaler.get_scale() == 2.0**39
    assert all(
        torch.equal(a, b) for a, b in zip(before, trainer.model.parameters(), strict=True)
    )

    trainer.scaler.load_state_dict({**trainer.scaler.state_dict(), "scale": 2.0**26})
    summary = trainer.train(install_signal_handlers=False)
    assert summary["global_step"] == 15
    assert summary["dtype"] == "float16"
    assert 0 < summary["skipped_steps"] < 15
    assert any(
        not torch.equal(a, b) for a, b in zip(before, trainer.model.parameters(), strict=True)
    )
    assert all(bool(torch.isfinite(p).all()) for p in trainer.model.parameters())


def test_persistent_overflow_aborts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _trainer(
        _write_data(tmp_path / "data"), tmp_path, runtime=FP16_ON_CPU, max_steps=50,
        eval_interval=100,
    )
    monkeypatch.setattr(trainer, "_optimization_step", lambda: (float("nan"), float("nan"), True))
    with pytest.raises(RuntimeError, match="20 pasos seguidos"):
        trainer.train(install_signal_handlers=False)
    assert "NaN" not in trainer.tracker.metrics_path.read_text(encoding="utf-8")


def test_fp16_resume_is_exact_from_another_folder(tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    reference = _trainer(data, tmp_path / "ref", runtime=FP16_ON_CPU)
    expected = reference.train(install_signal_handlers=False)

    first = _trainer(data, tmp_path / "s1", runtime=FP16_ON_CPU)
    first.scaler.load_state_dict({**first.scaler.state_dict(), "_growth_tracker": 7})
    first.train(install_signal_handlers=False, max_session_steps=2)
    source = first.checkpoint_root
    snapshot = {p: p.stat().st_mtime_ns for p in source.rglob("*")}

    second = _trainer(data, tmp_path / "s2", runtime=FP16_ON_CPU, seed=999)
    second.resume_from(resolve_checkpoint_path(second.checkpoint_root, str(source)))
    assert second.scaler.state_dict()["_growth_tracker"] == 9
    assert second.sampler is not None and second.sampler.cursor == 16
    actual = second.train(install_signal_handlers=False)

    assert actual["global_step"] == 4
    assert actual["tokens_seen"] == expected["tokens_seen"] == 4 * 128
    assert actual["last_train_loss"] == expected["last_train_loss"]
    _assert_same_weights(second.model, reference.model, atol=0.0)
    assert {p: p.stat().st_mtime_ns for p in source.rglob("*")} == snapshot
    assert (second.checkpoint_root / "step_00000004").is_dir()


def test_checkpoint_v1_is_readable_and_sampler_modes_do_not_mix(tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    runtime = TrainingRuntime()
    old = _trainer(data, tmp_path / "old", runtime=runtime, sampler_mode="random")
    old.train(install_signal_handlers=False, max_session_steps=1)
    ckpt = resolve_checkpoint_path(old.checkpoint_root, "latest")

    # Se reescribe con el formato de la Fase 05, que no tenía los campos nuevos.
    state_path = ckpt / "trainer_state.pt"
    payload = torch.load(state_path, weights_only=False)
    assert payload["format_version"] == "ciryn_ckpt_v2"
    payload["format_version"] = "ciryn_ckpt_v1"
    for key in ("scaler_state_dict", "sampler_state", "skipped_steps"):
        del payload[key]
    del payload["rng_states"]["cuda"]
    torch.save(payload, state_path)

    resumed = _trainer(data, tmp_path / "new", runtime=runtime, sampler_mode="random", seed=7)
    assert resumed.resume_from(ckpt, verify_checksums=False).global_step == 1
    _assert_same_weights(resumed.model, old.model, atol=0.0)

    sequential = _trainer(data, tmp_path / "seq", runtime=runtime)
    with pytest.raises(ValueError, match="no guarda la posición"):
        sequential.resume_from(ckpt, verify_checksums=False)


def _gloo_available() -> bool:
    try:
        torch.distributed.ProcessGroupGloo.create_default_device()
    except RuntimeError:
        return False
    return True


def _run_two_processes(args: list[str], env: dict[str, str], logs: Path) -> None:
    """Equivale a `torchrun --nproc_per_node=2`, que en Windows falla por libuv."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    processes = []
    for rank in range(2):
        rank_env = {
            **env,
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "2",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "USE_LIBUV": "0",
        }
        log = (logs / f"rank{rank}.txt").open("w", encoding="utf-8")
        processes.append(
            (subprocess.Popen(args, env=rank_env, stdout=log, stderr=subprocess.STDOUT), log)
        )
    try:
        codes = [process.wait(timeout=120) for process, _ in processes]
    finally:
        for process, log in processes:
            process.kill()
            log.close()
    output = "\n".join((logs / f"rank{r}.txt").read_text(encoding="utf-8") for r in range(2))
    assert codes == [0, 0], output


@pytest.mark.skipif(not _gloo_available(), reason="PyTorch sin gloo (2.9 en Windows)")
def test_two_processes_match_single_process_and_resume(tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump({"model": MODEL}), encoding="utf-8")
    hardware = {"ddp_enabled": True, "num_threads": 1, "max_ram_gb": 8.0}
    (tmp_path / "train.yaml").write_text(
        yaml.safe_dump({"hardware": hardware, "training": TRAIN}), encoding="utf-8"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "PYTHONIOENCODING": "utf-8",
        "CIRYN_EXPERIMENTS_DIR": str(tmp_path / "experiments"),
        "CIRYN_LOG_DIR": str(tmp_path / "logs"),
    }
    base = [
        sys.executable, str(REPO_ROOT / "scripts/train.py"),
        "--model-config", str(tmp_path / "model.yaml"),
        "--config", str(tmp_path / "train.yaml"),
        "--tokenized-dir", str(data),
        "--experiment-id", "DDP",
        "--no-diagnostic-samples",
    ]
    session_1, session_2 = tmp_path / "session_1", tmp_path / "session_2"
    _run_two_processes(
        [*base, "--checkpoint-root", str(session_1), "--max-session-steps", "2"], env, tmp_path
    )
    _run_two_processes(
        [*base, "--checkpoint-root", str(session_2), "--resume", str(session_1 / "DDP")],
        env,
        tmp_path,
    )

    single = _trainer(data, tmp_path / "single", runtime=TrainingRuntime())
    expected = single.train(install_signal_handlers=False)
    summary = json.loads((tmp_path / "experiments/DDP/summary.json").read_text(encoding="utf-8"))
    assert (summary["world_size"], summary["grad_accum_steps"]) == (2, 2)
    assert (single.grad_accum_steps, expected["world_size"]) == (4, 1)
    assert summary["global_step"] == 4
    assert summary["tokens_seen"] == expected["tokens_seen"]
    assert summary["last_train_loss"] == pytest.approx(expected["last_train_loss"], abs=1e-5)
    assert summary["last_eval"]["val_mean_loss"] == pytest.approx(
        expected["last_eval"]["val_mean_loss"], abs=1e-5
    )

    parallel = CIRYNTransformer(ModelConfig(**MODEL))
    parallel.load_safetensors(session_2 / "DDP/step_00000004/model.safetensors")
    _assert_same_weights(parallel, single.model, atol=1e-5)

    metrics = (tmp_path / "experiments/DDP/metrics.jsonl").read_text(encoding="utf-8")
    steps = [json.loads(line) for line in metrics.splitlines()]
    assert [m["step"] for m in steps if m["event"] == "train_step"] == [1, 2, 3, 4]
