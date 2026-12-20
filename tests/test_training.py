"""Pruebas unitarias y de integración del motor de entrenamiento (Fase 05)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ciryn.config import HardwareConfig, ModelConfig, TrainConfig
from ciryn.model import CIRYNTransformer
from ciryn.training import (
    CIRYNTrainer,
    ExperimentTracker,
    MemmapDataset,
    SessionLock,
    StopFlagController,
    TrainingState,
    build_adamw_optimizer,
    compute_cosine_warmup_lr,
    list_step_checkpoints,
    load_training_checkpoint,
    prune_old_checkpoints,
    read_active_lock,
    resolve_checkpoint_path,
    save_training_checkpoint,
    verify_checkpoint_integrity,
)
from ciryn.utils import set_global_seed


def _tiny_model_config(*, vocab_size: int = 512, max_seq_len: int = 32) -> ModelConfig:
    return ModelConfig(
        name="CIRYN-Tiny-Test",
        vocab_size=vocab_size,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=max_seq_len,
        tie_word_embeddings=True,
        dropout=0.0,
    )


def _write_synthetic_bin(path: Path, *, num_tokens: int, vocab_size: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, vocab_size, size=num_tokens, dtype=np.uint16)
    arr.tofile(path)
    return path


def test_cosine_warmup_lr_schedule_exact_points() -> None:
    lr_max = 6.0e-4
    lr_min = 6.0e-5
    max_steps = 100
    warmup_steps = 10

    # Paso 0 -> 1/10 del pico; paso 9 -> pico exacto lr_max
    assert math.isclose(
        compute_cosine_warmup_lr(
            0, max_steps=max_steps, warmup_steps=warmup_steps, lr_max=lr_max, lr_min=lr_min
        ),
        lr_max * 0.1,
        rel_tol=1e-9,
    )
    assert math.isclose(
        compute_cosine_warmup_lr(
            9, max_steps=max_steps, warmup_steps=warmup_steps, lr_max=lr_max, lr_min=lr_min
        ),
        lr_max,
        rel_tol=1e-9,
    )
    # Punto medio del decaimiento cosenoidal: t=55 -> ratio=0.5 -> promedio exacto
    assert math.isclose(
        compute_cosine_warmup_lr(
            54, max_steps=max_steps, warmup_steps=warmup_steps, lr_max=lr_max, lr_min=lr_min
        ),
        0.5 * (lr_max + lr_min),
        rel_tol=1e-9,
    )
    # Paso final -> lr_min exacto
    assert math.isclose(
        compute_cosine_warmup_lr(
            99, max_steps=max_steps, warmup_steps=warmup_steps, lr_max=lr_max, lr_min=lr_min
        ),
        lr_min,
        rel_tol=1e-9,
    )
    # Sin warmup: paso 0 -> lr_max, último paso -> lr_min
    assert math.isclose(
        compute_cosine_warmup_lr(0, max_steps=20, warmup_steps=0, lr_max=lr_max, lr_min=lr_min),
        lr_max,
        rel_tol=1e-9,
    )
    assert math.isclose(
        compute_cosine_warmup_lr(19, max_steps=20, warmup_steps=0, lr_max=lr_max, lr_min=lr_min),
        lr_min,
        rel_tol=1e-9,
    )


def test_adamw_param_groups_exclude_1d_and_deduplicate_weight_tying() -> None:
    model_cfg = _tiny_model_config()
    model = CIRYNTransformer(model_cfg)
    train_cfg = TrainConfig(seq_len=16, max_steps=10, warmup_steps=2, weight_decay=0.1)

    optimizer, stats = build_adamw_optimizer(model, train_cfg)

    assert len(optimizer.param_groups) == 2
    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == pytest.approx(0.1)
    assert no_decay_group["weight_decay"] == 0.0

    for p in decay_group["params"]:
        assert p.ndim >= 2
    for p in no_decay_group["params"]:
        assert p.ndim < 2

    # 2 capas * 2 RMSNorm + 1 final_norm = 5 tensores 1D
    assert stats["no_decay_tensors"] == 2 * model_cfg.n_layers + 1
    assert stats["total_unique_params"] == model.count_parameters()


def test_overfit_synthetic_batches() -> None:
    set_global_seed(77)
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    model = CIRYNTransformer(model_cfg)
    train_cfg = TrainConfig(
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=120,
        warmup_steps=5,
        lr_max=5.0e-3,
        lr_min=1.0e-3,
        weight_decay=0.0,
    )
    optimizer, _ = build_adamw_optimizer(model, train_cfg)

    rng = torch.Generator().manual_seed(123)
    seq = torch.randint(0, model_cfg.vocab_size, (2, 17), generator=rng, dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]

    model.eval()
    with torch.no_grad():
        init_loss = float(model(x, targets=y).loss.item())  # type: ignore[union-attr]
    assert init_loss > 4.5

    model.train()
    final_loss = init_loss
    for _ in range(90):
        optimizer.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(out.loss.item())

    assert final_loss < 0.25, f"El modelo no logró sobreajustar 2 secuencias: loss={final_loss:.4f}"


def test_grad_accum_numerical_equivalence() -> None:
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    train_cfg_ref = TrainConfig(
        seq_len=16, micro_batch_size=4, grad_accum_steps=1, max_steps=5, warmup_steps=1
    )
    train_cfg_acc = TrainConfig(
        seq_len=16, micro_batch_size=2, grad_accum_steps=2, max_steps=5, warmup_steps=1
    )

    set_global_seed(99)
    model_ref = CIRYNTransformer(model_cfg)
    set_global_seed(99)
    model_acc = CIRYNTransformer(model_cfg)

    opt_ref, _ = build_adamw_optimizer(model_ref, train_cfg_ref)
    opt_acc, _ = build_adamw_optimizer(model_acc, train_cfg_acc)

    gen = torch.Generator().manual_seed(555)
    x_full = torch.randint(0, model_cfg.vocab_size, (4, 16), generator=gen, dtype=torch.long)
    y_full = torch.randint(0, model_cfg.vocab_size, (4, 16), generator=gen, dtype=torch.long)

    # Referencia: 1 paso con B=4, accum=1
    opt_ref.zero_grad(set_to_none=True)
    out_ref = model_ref(x_full, targets=y_full)
    assert out_ref.loss is not None
    out_ref.loss.backward()
    opt_ref.step()

    # Acumulación: 2 micro-pasos con B=2, accum=2
    opt_acc.zero_grad(set_to_none=True)
    loss_acc_total = 0.0
    for idx in range(2):
        xb = x_full[idx * 2 : (idx + 1) * 2]
        yb = y_full[idx * 2 : (idx + 1) * 2]
        out_b = model_acc(xb, targets=yb)
        assert out_b.loss is not None
        loss_acc_total += float(out_b.loss.item()) / 2.0
        (out_b.loss / 2.0).backward()
    opt_acc.step()

    assert math.isclose(float(out_ref.loss.item()), loss_acc_total, abs_tol=1e-5)
    for (name, p_ref), (_, p_acc) in zip(
        model_ref.named_parameters(), model_acc.named_parameters(), strict=True
    ):
        assert torch.allclose(p_ref, p_acc, atol=1e-5, rtol=1e-5), (
            f"Divergencia grad_accum en parámetro {name}"
        )


def test_exact_bit_for_bit_resume(tmp_path: Path) -> None:
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    train_bin = _write_synthetic_bin(
        tmp_path / "train.bin", num_tokens=2048, vocab_size=256, seed=1
    )
    val_es_bin = _write_synthetic_bin(
        tmp_path / "val_es.bin", num_tokens=512, vocab_size=256, seed=2
    )
    val_en_bin = _write_synthetic_bin(
        tmp_path / "val_en.bin", num_tokens=512, vocab_size=256, seed=3
    )

    train_cfg = TrainConfig(
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=6,
        warmup_steps=2,
        log_interval=2,
        eval_interval=6,
        eval_batches=4,
        checkpoint_interval=100,
        keep_last_k=3,
        diagnostic_max_new_tokens=0,
    )
    hw_cfg = HardwareConfig(num_threads=2, max_ram_gb=4.0)

    # Corrida A: 6 pasos continuos sin interrupción
    set_global_seed(2026)
    model_cont = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        trainer_cont = CIRYNTrainer(
            model=model_cont,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=tmp_path / "ckpt_cont",
            tracker=ExperimentTracker(tmp_path / "exp", "CONT"),
            config_resolved={"run": "cont"},
            seed=2026,
        )
        summary_cont = trainer_cont.train(install_signal_handlers=False)

    # Corrida B: 3 pasos -> checkpoint -> nuevo modelo/optimizador -> resume -> 3 pasos
    ckpt_split_root = tmp_path / "ckpt_split"
    set_global_seed(2026)
    model_part1 = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        trainer_part1 = CIRYNTrainer(
            model=model_part1,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=ckpt_split_root,
            tracker=ExperimentTracker(tmp_path / "exp", "SPLIT"),
            config_resolved={"run": "split"},
            seed=2026,
        )
        summary_p1 = trainer_part1.train(max_session_steps=3, install_signal_handlers=False)
        assert summary_p1["stop_reason"] == "max_session_steps"
        assert summary_p1["global_step"] == 3

    # Semilla deliberadamente distinta para comprobar que el checkpoint restaura TODO el RNG
    set_global_seed(999999)
    model_part2 = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        trainer_part2 = CIRYNTrainer(
            model=model_part2,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=ckpt_split_root,
            tracker=ExperimentTracker(tmp_path / "exp", "SPLIT"),
            config_resolved={"run": "split"},
            seed=999999,
        )
        latest_dir = resolve_checkpoint_path(ckpt_split_root, "latest")
        assert latest_dir.name == "step_00000003"
        trainer_part2.resume_from(latest_dir, verify_checksums=True)
        summary_p2 = trainer_part2.train(install_signal_handlers=False)

    assert summary_p2["global_step"] == 6
    assert summary_p2["tokens_seen"] == summary_cont["tokens_seen"]
    assert math.isclose(
        summary_p2["last_train_loss"], summary_cont["last_train_loss"], abs_tol=1e-6
    )
    assert math.isclose(
        summary_p2["last_eval"]["val_mean_loss"],
        summary_cont["last_eval"]["val_mean_loss"],
        abs_tol=1e-6,
    )
    assert summary_p2["initial_eval"] is not None
    for (name, p_cont), (_, p_resumed) in zip(
        model_cont.named_parameters(), model_part2.named_parameters(), strict=True
    ):
        assert torch.allclose(p_cont, p_resumed, atol=1e-6, rtol=1e-6), (
            f"Pesos divergentes tras reanudación exacta en {name}"
        )


@pytest.mark.parametrize("target_file", ["model.safetensors", "trainer_state.pt"])
def test_checkpoint_detects_single_byte_corruption(tmp_path: Path, target_file: str) -> None:
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    model = CIRYNTransformer(model_cfg)
    train_cfg = TrainConfig(seq_len=16, max_steps=10, warmup_steps=2)
    optimizer, _ = build_adamw_optimizer(model, train_cfg)
    rng = np.random.default_rng(11)

    info = save_training_checkpoint(
        tmp_path / "ckpts",
        model=model,
        optimizer=optimizer,
        sampler_rng=rng,
        state=TrainingState(
            global_step=1,
            tokens_seen=1024,
            best_val_loss=5.0,
            experiment_id="CORRUPT-TEST",
            elapsed_train_seconds=1.2,
        ),
        config_resolved={"test": True},
    )
    verify_checkpoint_integrity(info.path)
    for name in ("config_resolved.json", "checksums.json"):  # LF en todo sistema (ADR-010)
        assert b"\r" not in (info.path / name).read_bytes()

    # Corromper exactamente 1 byte del archivo objetivo
    corrupted = info.path / target_file
    raw = bytearray(corrupted.read_bytes())
    raw[-1] ^= 0xFF
    corrupted.write_bytes(bytes(raw))

    fresh = CIRYNTransformer(model_cfg)
    with pytest.raises(ValueError, match="Corrupción detectada"):
        load_training_checkpoint(info.path, model=fresh, verify_checksums=True)


def test_checkpoint_rotation_keeps_recent_protects_best_and_milestones(tmp_path: Path) -> None:
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    model = CIRYNTransformer(model_cfg)
    train_cfg = TrainConfig(seq_len=16, max_steps=10, warmup_steps=2)
    optimizer, _ = build_adamw_optimizer(model, train_cfg)
    rng = np.random.default_rng(7)
    root = tmp_path / "ckpts"

    for step in range(1, 6):
        save_training_checkpoint(
            root,
            model=model,
            optimizer=optimizer,
            sampler_rng=rng,
            state=TrainingState(
                global_step=step,
                tokens_seen=step * 512,
                best_val_loss=4.0,
                experiment_id="ROT-TEST",
                elapsed_train_seconds=float(step),
            ),
            config_resolved={"step": step},
            update_latest_pointer=True,
        )

    save_training_checkpoint(
        root,
        model=model,
        optimizer=optimizer,
        sampler_rng=rng,
        state=TrainingState(
            global_step=3,
            tokens_seen=1536,
            best_val_loss=3.5,
            experiment_id="ROT-TEST",
            elapsed_train_seconds=3.0,
        ),
        config_resolved={"best": True},
        dirname="best",
        update_latest_pointer=False,
    )

    removed = prune_old_checkpoints(root, keep_last_k=2, protected_steps={2})
    removed_names = {p.name for p in removed}
    assert removed_names == {"step_00000001", "step_00000003"}

    remaining_steps = [step for step, _ in list_step_checkpoints(root)]
    assert remaining_steps == [2, 4, 5]
    assert (root / "best").is_dir()
    assert resolve_checkpoint_path(root, "best") == (root / "best")
    assert resolve_checkpoint_path(root, "latest") == (root / "step_00000005")


def test_stop_file_graceful_shutdown_and_exact_resume(tmp_path: Path) -> None:
    model_cfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    train_bin = _write_synthetic_bin(
        tmp_path / "train.bin", num_tokens=2048, vocab_size=256, seed=10
    )
    val_es_bin = _write_synthetic_bin(
        tmp_path / "val_es.bin", num_tokens=512, vocab_size=256, seed=11
    )
    val_en_bin = _write_synthetic_bin(
        tmp_path / "val_en.bin", num_tokens=512, vocab_size=256, seed=12
    )
    train_cfg = TrainConfig(
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=5,
        warmup_steps=2,
        log_interval=1,
        eval_interval=5,
        eval_batches=2,
        checkpoint_interval=100,
        keep_last_k=3,
        diagnostic_max_new_tokens=0,
    )
    hw_cfg = HardwareConfig(num_threads=2, max_ram_gb=4.0)

    # Referencia continua de 5 pasos
    set_global_seed(303)
    model_ref = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        ref_trainer = CIRYNTrainer(
            model=model_ref,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=tmp_path / "ref_ckpt",
            tracker=ExperimentTracker(tmp_path / "exp", "STOP_REF"),
            config_resolved={"mode": "ref"},
            seed=303,
        )
        summary_ref = ref_trainer.train(install_signal_handlers=False)

    # Corrida interrumpida por archivo bandera tras paso 2
    ckpt_root = tmp_path / "flag_ckpt"
    stop_flag = ckpt_root / "STOP_REQUESTED.flag"
    set_global_seed(303)
    model_p1 = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        p1_tracker = ExperimentTracker(tmp_path / "exp", "STOP_FLAG")
        orig_log = p1_tracker.log_metric

        def _trigger_stop_at_step2(record: dict[str, object]) -> None:
            orig_log(record)
            if record.get("event") == "train_step" and record.get("step") == 2:
                StopFlagController(stop_flag).request_stop(reason="test_trigger")

        p1_tracker.log_metric = _trigger_stop_at_step2  # type: ignore[method-assign]
        t1 = CIRYNTrainer(
            model=model_p1,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=ckpt_root,
            tracker=p1_tracker,
            config_resolved={"mode": "flag"},
            seed=303,
            stop_file=stop_flag,
        )
        summary_p1 = t1.train(install_signal_handlers=False)

    assert summary_p1["stop_reason"] == "stop_file_requested"
    assert summary_p1["global_step"] == 2
    assert not stop_flag.exists()

    latest = resolve_checkpoint_path(ckpt_root, "latest")
    assert latest.name == "step_00000002"
    verify_checkpoint_integrity(latest)

    # Reanudación hasta paso 5 y verificación bit-a-bit contra referencia continua
    set_global_seed(888)
    model_p2 = CIRYNTransformer(model_cfg)
    with (
        MemmapDataset(train_bin, seq_len=16) as tr_ds,
        MemmapDataset(val_es_bin, seq_len=16) as es_ds,
        MemmapDataset(val_en_bin, seq_len=16) as en_ds,
    ):
        t2 = CIRYNTrainer(
            model=model_p2,
            train_cfg=train_cfg,
            hw_cfg=hw_cfg,
            train_ds=tr_ds,
            val_es_ds=es_ds,
            val_en_ds=en_ds,
            checkpoint_root=ckpt_root,
            tracker=ExperimentTracker(tmp_path / "exp", "STOP_FLAG"),
            config_resolved={"mode": "flag"},
            seed=888,
            stop_file=stop_flag,
        )
        t2.resume_from(latest, verify_checksums=True)
        summary_p2 = t2.train(install_signal_handlers=False)

    assert summary_p2["global_step"] == 5
    assert math.isclose(
        summary_p2["last_train_loss"], summary_ref["last_train_loss"], abs_tol=1e-6
    )
    for (_, p_ref), (_, p_res) in zip(
        model_ref.named_parameters(), model_p2.named_parameters(), strict=True
    ):
        assert torch.allclose(p_ref, p_res, atol=1e-6, rtol=1e-6)


def test_session_lock_blocks_active_pid_and_recovers_stale_lock(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "lock_test"
    lock_file = ckpt_root / "TRAINING_ACTIVE.lock"

    # Lock huérfano con PID inexistente se limpia automáticamente
    ckpt_root.mkdir(parents=True, exist_ok=True)
    lock_file.write_text('{"pid": 99999999, "experiment_id": "STALE"}', encoding="utf-8")
    assert read_active_lock(ckpt_root) is None
    assert not lock_file.exists()

    # Lock activo del proceso actual
    with SessionLock(ckpt_root, experiment_id="EXP-LIVE", max_session_minutes=180.0, threads=4):
        active = read_active_lock(ckpt_root)
        assert active is not None
        assert active.experiment_id == "EXP-LIVE"
        assert active.threads == 4

    assert read_active_lock(ckpt_root) is None
    assert not lock_file.exists()


def test_anneal_config_and_init_from_release_verifies_sha256(tmp_path: Path) -> None:
    import importlib.util
    import json

    from ciryn.config import load_project_config
    from ciryn.training import compute_file_sha256

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / "configs" / "base.yaml",
        override_paths=(
            repo / "configs" / "model" / "small_10m.yaml",
            repo / "configs" / "train" / "anneal_small_v1.yaml",
        ),
        env={},
    )
    assert cfg.training is not None
    assert cfg.training.max_steps == 1220
    assert cfg.training.total_planned_tokens == 39_976_960
    assert cfg.training.eval_tokenized_dir == Path("data/tokenized/v1")
    assert cfg.training.init_from_release == Path("checkpoints/releases/CIRYN-1-small-v0.5.0-alpha")
    assert cfg.training.lr_max == pytest.approx(1.0e-4)
    assert cfg.training.lr_min == pytest.approx(5.0e-6)

    # Cargar helper _load_verified_release_weights de scripts/train.py
    spec = importlib.util.spec_from_file_location("ciryn_train_script", repo / "scripts/train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mcfg = _tiny_model_config(vocab_size=256, max_seq_len=32)
    src_model = CIRYNTransformer(mcfg)
    rel_dir = tmp_path / "CIRYN-1-tiny-v0.5.0-alpha"
    rel_dir.mkdir()
    sha = src_model.save_safetensors(rel_dir / "model.safetensors")
    (rel_dir / "checksums.json").write_text(
        json.dumps({"model.safetensors": sha}), encoding="utf-8"
    )

    dst_model = CIRYNTransformer(mcfg)
    loaded_sha = mod._load_verified_release_weights(dst_model, rel_dir)
    assert loaded_sha == sha
    assert compute_file_sha256(rel_dir / "model.safetensors") == sha
    for (_, p1), (_, p2) in zip(
        src_model.named_parameters(), dst_model.named_parameters(), strict=True
    ):
        assert torch.equal(p1, p2)

    # Corrupción de 1 byte debe abortar inmediatamente
    raw = bytearray((rel_dir / "model.safetensors").read_bytes())
    raw[-1] ^= 0xFF
    (rel_dir / "model.safetensors").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Corrupción SHA-256"):
        mod._load_verified_release_weights(dst_model, rel_dir)
