"""Pruebas unitarias e integración del ajuste conversacional SFT (Fase 08)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from ciryn.config import HardwareConfig, ModelConfig, SFTConfig, load_project_config
from ciryn.data.sft_dataset import (
    IGNORE_INDEX,
    EncodedChatExample,
    SFTDataset,
    collate_sft_batch,
    encode_chat_example,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import (
    CIRYNSFTTrainer,
    ExperimentTracker,
    MemmapDataset,
    compute_file_sha256,
    sft_trainer,
)
from ciryn.utils import set_global_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_tok() -> CIRYNTokenizer:
    tok_dir = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    if not tok_dir.exists():
        pytest.skip("Tokenizador CIRYN-Tok-v1 no encontrado.")
    return CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)


def test_loss_mask_exact_single_and_multi_turn() -> None:
    tok = _load_tok()
    messages = [
        {"role": "system", "content": "Eres CIRYN-1."},
        {"role": "user", "content": "Hola, ¿quién eres?"},
        {"role": "assistant", "content": "Soy CIRYN-1."},
        {"role": "user", "content": "¿Qué idiomas hablas?"},
        {"role": "assistant", "content": "Español e inglés."},
    ]
    enc = encode_chat_example(messages, tok, max_seq_len=512)
    assert enc is not None
    assert enc.turns_kept == 2
    assert len(enc.input_ids) == len(enc.labels)

    # Verificar que todos los <|im_end|> de assistant están activos y los de system/user en -100
    im_end_positions = [i for i, tid in enumerate(enc.input_ids) if tid == tok.im_end_id]
    # 5 turnos totales: sys(0), user(1), asst(2), user(3), asst(4)
    assert len(im_end_positions) == 5
    assert enc.labels[im_end_positions[0]] == IGNORE_INDEX  # system
    assert enc.labels[im_end_positions[1]] == IGNORE_INDEX  # user 1
    assert enc.labels[im_end_positions[2]] == tok.im_end_id  # assistant 1 (ACTIVO!)
    assert enc.labels[im_end_positions[3]] == IGNORE_INDEX  # user 2
    assert enc.labels[im_end_positions[4]] == tok.im_end_id  # assistant 2 (ACTIVO!)

    # Verificar que todos los tokens de system y user están en -100
    for pos, (tid, lbl) in enumerate(zip(enc.input_ids, enc.labels, strict=True)):
        if tid in (tok.im_start_id, tok.system_id, tok.user_id, tok.assistant_id):
            assert lbl == IGNORE_INDEX, f"Token especial de cabecera en pos {pos} debe ser -100"
        if lbl != IGNORE_INDEX:
            assert lbl == tid

    # Verificar alineación desplazada en collate_sft_batch y padding en -100
    x, y = collate_sft_batch([enc], pad_id=tok.pad_id, max_seq_len=512, pad_multiple=8)
    assert x.shape == y.shape
    assert x.shape[1] % 8 == 0
    assert (y == tok.im_end_id).sum().item() == 2
    # El padding final debe estar completamente en -100
    real_shifted = len(enc.input_ids) - 1
    if x.shape[1] > real_shifted:
        assert (x[0, real_shifted:] == tok.pad_id).all()
        assert (y[0, real_shifted:] == IGNORE_INDEX).all()


def test_loss_mask_gradient_only_on_assistant_and_im_end() -> None:
    tok = _load_tok()
    cfg = ModelConfig(
        name="CIRYN-SFT-Tiny",
        vocab_size=tok.vocab_size,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    set_global_seed(11)
    model = CIRYNTransformer(cfg)

    msgs = [
        {"role": "system", "content": "Eres CIRYN-1."},
        {"role": "user", "content": "Di hola."},
        {"role": "assistant", "content": "Hola amigo."},
    ]
    enc = encode_chat_example(msgs, tok, max_seq_len=128)
    assert enc is not None
    x, y = collate_sft_batch([enc], pad_id=tok.pad_id, max_seq_len=128, pad_multiple=1)

    out = model(x, targets=y, ignore_index=IGNORE_INDEX)
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert float(model.tok_emb.weight.grad.abs().sum().item()) > 0.0

    # El gradiente respecto a los logits en posiciones enmascaradas (-100) debe ser exactamente 0.0
    logits = out.logits.detach().requires_grad_(True)
    loss_manual = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    loss_manual.backward()
    assert logits.grad is not None
    masked_positions = y[0] == IGNORE_INDEX
    active_positions = y[0] != IGNORE_INDEX
    assert float(logits.grad[0, masked_positions].abs().max().item()) == 0.0
    assert float(logits.grad[0, active_positions].abs().min().item()) >= 0.0
    assert float(logits.grad[0, active_positions].abs().max().item()) > 0.0


def test_safe_multi_turn_truncation_never_cuts_im_end() -> None:
    tok = _load_tok()
    long_turn = "Esta es una respuesta larga de prueba sobre ciencia y tecnología. " * 6
    msgs = [
        {"role": "system", "content": "Eres CIRYN-1."},
        {"role": "user", "content": "Turno uno."},
        {"role": "assistant", "content": "Respuesta corta uno."},
        {"role": "user", "content": "Turno dos muy extenso."},
        {"role": "assistant", "content": long_turn},
    ]
    # Con max_seq_len=64 debe conservar únicamente el turno 1 completo con su <|im_end|> intacto
    enc = encode_chat_example(msgs, tok, max_seq_len=64)
    assert enc is not None
    assert enc.turns_kept == 1
    assert len(enc.input_ids) <= 64
    assert enc.input_ids[-1] == tok.im_end_id
    assert enc.labels[-1] == tok.im_end_id

    # Si ni siquiera el primer turno cabe, devuelve None (nunca trunca a la mitad)
    too_long_first = [
        {"role": "system", "content": "Eres CIRYN-1."},
        {"role": "user", "content": long_turn},
        {"role": "assistant", "content": long_turn},
    ]
    assert encode_chat_example(too_long_first, tok, max_seq_len=32) is None


def test_curated_identity_and_chat_eval_have_zero_overlap() -> None:
    curated_path = REPO_ROOT / "data_curated" / "ciryn_identity_es_en.jsonl"
    eval_path = REPO_ROOT / "configs" / "eval" / "chat_eval_v1.yaml"
    assert curated_path.exists()
    assert eval_path.exists()

    eval_data = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
    assert len(eval_data["prompts"]) == 80
    eval_cats = {p["category"] for p in eval_data["prompts"]}
    assert len(eval_cats) == 8

    eval_user_set = {
        str(m["content"]).strip().lower()
        for item in eval_data["prompts"]
        for m in item["messages"]
        if m["role"] == "user"
    }

    curated_rows = [
        json.loads(line)
        for line in curated_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(curated_rows) >= 300
    for row in curated_rows:
        for m in row["messages"]:
            if m["role"] == "user":
                assert str(m["content"]).strip().lower() not in eval_user_set


def test_sft_trainer_preserves_alpha_checkpoint_immutability(tmp_path: Path) -> None:
    tok = _load_tok()
    cfg = ModelConfig(
        name="CIRYN-SFT-Immut",
        vocab_size=tok.vocab_size,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    set_global_seed(7)
    base_model = CIRYNTransformer(cfg)
    alpha_dir = tmp_path / "alpha_base"
    alpha_path = alpha_dir / "model.safetensors"
    orig_sha = base_model.save_safetensors(alpha_path)

    # Cargar en modelo SFT separado y ejecutar 2 pasos
    sft_model = CIRYNTransformer(cfg)
    sft_model.load_safetensors(alpha_path, expected_sha256=orig_sha)

    sample_msgs = [
        {"role": "system", "content": "Eres CIRYN-1."},
        {"role": "user", "content": "¿Quién eres?"},
        {"role": "assistant", "content": "Soy CIRYN-1, modelo experimental."},
    ]
    enc = encode_chat_example(sample_msgs, tok, max_seq_len=128)
    assert enc is not None
    ds = SFTDataset([enc] * 8, pad_id=tok.pad_id, max_seq_len=128)
    sft_cfg = SFTConfig(
        seq_len=128,
        micro_batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        lr_max=1.0e-3,
        lr_min=1.0e-4,
        log_interval=1,
        evals_per_epoch=1,
    )
    trainer = CIRYNSFTTrainer(
        model=sft_model,
        sft_cfg=sft_cfg,
        hw_cfg=HardwareConfig(num_threads=2, max_ram_gb=4.0),
        train_ds=ds,
        val_sft_es=ds,
        val_sft_en=ds,
        val_pretrain_es=None,
        val_pretrain_en=None,
        pretrain_replay_ds=None,
        checkpoint_root=tmp_path / "sft_ckpt",
        tracker=ExperimentTracker(tmp_path / "exp", "SFT_IMMUT"),
        config_resolved={"test": True},
        seed=7,
    )
    summary = trainer.train(max_steps_override=2, install_signal_handlers=False)
    assert summary["global_step"] == 2
    assert (tmp_path / "sft_ckpt" / "best" / "model.safetensors").exists()
    # El archivo Alpha original permanece 100% intacto (Regla 17)
    assert compute_file_sha256(alpha_path) == orig_sha


def test_load_sft_yaml_config() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "sft" / "sft_small_v1.yaml",
        ),
        env={},
    )
    assert cfg.sft is not None
    assert cfg.sft.seq_len == 512
    assert cfg.sft.epochs == 3
    assert cfg.sft.identity_repeat_factor == 3


def test_sft_v2_rag_context_masking_and_config_contract() -> None:
    from ciryn.inference import format_rag_context_prompt

    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "sft" / "sft_small_v2.yaml",
        ),
        env={},
    )
    assert cfg.sft is not None
    assert cfg.sft.init_checkpoint_dir == Path("checkpoints/releases/CIRYN-1-small-v0.5.0-alpha")
    assert cfg.sft.sft_data_dir == Path("data/sft/v2")
    assert cfg.sft.pretrain_replay_ratio == pytest.approx(0.15)
    assert cfg.sft.max_pretrain_loss_drift == pytest.approx(0.35)

    tok_dir = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    if not tok_dir.exists():
        pytest.skip("Tokenizador CIRYN-Tok-v1 no encontrado.")
    tok = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
    user_rag = format_rag_context_prompt(
        "¿Cuál es el código de acceso?",
        "La estación Boreal usa el código RX-509 desde 2024.",
        language="es",
    )
    ans = "Según el contexto, el código de acceso es RX-509."
    ex = encode_chat_example(
        [
            {"role": "system", "content": cfg.sft.system_prompt_es},
            {"role": "user", "content": user_rag},
            {"role": "assistant", "content": ans},
        ],
        tok,
        max_seq_len=512,
        language="es",
        source="test_rag",
    )
    assert ex is not None
    # Todos los tokens de system + [Contexto local]...[/Contexto local] + Pregunta deben tener -100
    asst_pos = ex.input_ids.index(tok.assistant_id)
    assert all(lbl == IGNORE_INDEX for lbl in ex.labels[: asst_pos + 2])
    # Solo la respuesta del asistente y <|im_end|> tienen gradiente activo
    supervised_ids = [
        tid for tid, lbl in zip(ex.input_ids, ex.labels, strict=True) if lbl != IGNORE_INDEX
    ]
    assert supervised_ids[-1] == tok.im_end_id
    decoded_sup = tok.decode(supervised_ids, skip_special_tokens=True)
    assert "RX-509" in decoded_sup
    assert "[Contexto local]" not in decoded_sup


def test_identity_repeat_count_reads_factor_and_polish() -> None:
    from ciryn.data.sft_dataset import identity_repeat_count

    assert identity_repeat_count("identity", 3, polish=False) == 3
    assert identity_repeat_count("identity", 2, polish=False) == 2
    assert identity_repeat_count("identity", 3, polish=True) == 2
    assert identity_repeat_count("simple_qa", 3, polish=False) == 4
    assert identity_repeat_count("unknown_cat", 3, polish=False) == 2
    with pytest.raises(ValueError):
        identity_repeat_count("identity", 0, polish=False)


def test_sft_v2_idrep3_config_and_identity_curated_mentions_ciryn() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "sft" / "sft_small_v2_idrep3.yaml",
        ),
        env={},
    )
    assert cfg.sft is not None
    assert cfg.sft.identity_repeat_factor == 3
    path = REPO_ROOT / "data_curated" / "ciryn_identity_es_en.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ident = [r for r in rows if r.get("category") == "identity"]
    hits = sum(
        any(m["role"] == "assistant" and "CIRYN" in m["content"] for m in r["messages"])
        for r in ident
    )
    assert ident and hits / len(ident) >= 0.9


# --- Entrenador en GPU, reanudación, ponderación y freno de deriva (Fase 20, Act. 20.1) ---

_TINY = ModelConfig(
    name="CIRYN-SFT-F20",
    vocab_size=256,
    n_layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    max_seq_len=32,
)


def _example(length: int, supervised: int) -> EncodedChatExample:
    """Ejemplo sintético: solo los últimos `supervised` tokens llevan etiqueta."""
    ids = tuple(20 + (7 * length + 3 * i) % 200 for i in range(length))
    cut = length - supervised
    return EncodedChatExample(
        input_ids=ids,
        labels=(IGNORE_INDEX,) * cut + ids[cut:],
        language="es",
        source="test",
        num_supervised_tokens=supervised,
        turns_kept=1,
    )


def _dataset(*shapes: tuple[int, int]) -> SFTDataset:
    return SFTDataset([_example(*shape) for shape in shapes], max_seq_len=32)


def _trainer(
    root: Path,
    train_ds: SFTDataset,
    *,
    memmap: MemmapDataset | None = None,
    device: Any = "cpu",
    **cfg: Any,
) -> CIRYNSFTTrainer:
    set_global_seed(5)
    settings: dict[str, Any] = {
        "seq_len": 32,
        "micro_batch_size": 2,
        "grad_accum_steps": 2,
        "epochs": 3,
        "lr_max": 1.0e-3,
        "lr_min": 1.0e-4,
        "log_interval": 1,
        "evals_per_epoch": 1,
        "pretrain_eval_blocks": 4,
        "max_pretrain_loss_drift": 5.0,
        **cfg,
    }
    val_ds = _dataset((12, 5), (20, 9))
    return CIRYNSFTTrainer(
        model=CIRYNTransformer(_TINY),
        sft_cfg=SFTConfig(**settings),
        hw_cfg=HardwareConfig(device=device, max_ram_gb=16.0),
        train_ds=train_ds,
        val_sft_es=val_ds,
        val_sft_en=val_ds,
        val_pretrain_es=memmap,
        val_pretrain_en=memmap,
        pretrain_replay_ds=memmap,
        checkpoint_root=root / "ckpt",
        tracker=ExperimentTracker(root / "exp", "SFT_F20"),
        config_resolved={"test": True},
        seed=5,
    )


@pytest.fixture
def pretrain_bin(tmp_path: Path) -> Any:
    path = tmp_path / "pretrain.bin"
    np.random.default_rng(1).integers(20, 256, size=400, dtype=np.uint16).tofile(path)
    with MemmapDataset(path, seq_len=32) as dataset:
        yield dataset


def _without_times(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k != "eval_seconds"} for row in history]


def test_sft_session_limit_saves_and_resume_matches_uninterrupted_run(
    tmp_path: Path, pretrain_bin: MemmapDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_ds = _dataset(*[(8 + 2 * i, 2 + i) for i in range(8)])
    options: dict[str, Any] = {"memmap": pretrain_bin, "pretrain_replay_ratio": 0.4}

    full = _trainer(tmp_path / "full", train_ds, **options)
    expected = full.train(install_signal_handlers=False)
    assert expected["global_step"] == 6
    assert expected["stop_reason"] == "completed"

    # Reloj simulado de un minuto por paso: la sesión se corta tras el paso 3, sin evaluación
    first = _trainer(tmp_path / "first", train_ds, max_session_minutes=3.0, **options)
    with monkeypatch.context() as patch:
        clock = SimpleNamespace(perf_counter=lambda: 60.0 * first.global_step)
        patch.setattr(sft_trainer, "time", clock)
        partial = first.train(install_signal_handlers=False)
    assert partial["stop_reason"] == "max_session_minutes"
    checkpoint = first.checkpoint_root / "step_00000003"
    assert partial["global_step"] == 3 and checkpoint.is_dir()

    # Otra carpeta, como en Kaggle, donde la salida anterior es de solo lectura
    second = _trainer(tmp_path / "second", train_ds, **options)
    second.resume_from(checkpoint)
    assert second.baseline_pretrain_loss == full.baseline_pretrain_loss
    assert second.best_step == first.best_step == 2
    assert compute_file_sha256(
        second.checkpoint_root / "best" / "model.safetensors"
    ) == compute_file_sha256(first.checkpoint_root / "best" / "model.safetensors")
    resumed = second.train(install_signal_handlers=False)

    for name, tensor in full.model.state_dict().items():
        assert torch.equal(tensor, second.model.state_dict()[name]), name
    assert _without_times(resumed["eval_history"]) == _without_times(expected["eval_history"])
    for key in ("best_step", "tokens_seen", "supervised_tokens_seen", "last_train_loss"):
        assert resumed[key] == expected[key], key
    assert second.best_val_sft_loss == full.best_val_sft_loss
    assert (second._epoch_idx, second._cursor) == (full._epoch_idx, full._cursor)

    # Otro total de pasos cambiaría el learning rate
    other = _trainer(tmp_path / "other", train_ds, **options)
    other.resume_from(checkpoint)
    with pytest.raises(ValueError, match="learning rate"):
        other.train(max_steps_override=9, install_signal_handlers=False)


def test_accumulation_weights_fix_replay_share_and_split_rest_by_tokens() -> None:
    weights = sft_trainer.accumulation_weights([2048, 10, 30, 0], [True, False, False, False])
    assert weights == pytest.approx([0.25, 0.75 * 0.25, 0.75 * 0.75, 0.0])
    assert sft_trainer.accumulation_weights([64, 64], [True, True]) == pytest.approx([0.5, 0.5])
    assert sft_trainer.accumulation_weights([0, 0], [False, False]) == [0.0, 0.0]


def test_uneven_micro_batches_match_a_single_batch(tmp_path: Path) -> None:
    train_ds = _dataset((8, 2), (30, 25), (14, 5), (22, 11))
    runs = []
    for micro, accum in ((1, 4), (4, 1)):
        trainer = _trainer(
            tmp_path / f"m{micro}", train_ds, micro_batch_size=micro, grad_accum_steps=accum
        )
        summary = trainer.train(max_steps_override=1, install_signal_handlers=False)
        runs.append((summary["last_train_loss"], trainer.optimizer.state_dict()["state"]))
    (loss_a, state_a), (loss_b, state_b) = runs
    assert loss_a == pytest.approx(loss_b, abs=1e-5)
    for index, moments in state_a.items():  # exp_avg es proporcional al gradiente
        torch.testing.assert_close(
            moments["exp_avg"], state_b[index]["exp_avg"], rtol=1e-4, atol=1e-7
        )


def test_micro_batches_without_supervised_tokens_are_skipped(tmp_path: Path) -> None:
    mixed = _trainer(tmp_path / "mixed", _dataset((10, 0), (16, 6)), micro_batch_size=1)
    summary = mixed.train(max_steps_override=1, install_signal_handlers=False)
    assert summary["supervised_tokens_seen"] == 6
    assert math.isfinite(summary["last_train_loss"]) and summary["last_train_loss"] > 0.0
    assert all(torch.isfinite(p).all() for p in mixed.model.parameters())

    empty = _trainer(tmp_path / "empty", _dataset((10, 0), (16, 0)), micro_batch_size=1)
    before = {name: tensor.clone() for name, tensor in empty.model.state_dict().items()}
    empty.train(max_steps_override=1, install_signal_handlers=False)
    for name, tensor in empty.model.state_dict().items():
        assert torch.equal(tensor, before[name]), name


def _first_step(trainer: CIRYNSFTTrainer) -> tuple[float, list[torch.Tensor]]:
    """Pérdida y gradientes que recibe el optimizador en el primer paso."""
    grads: list[torch.Tensor] = []

    def capture() -> None:
        grads.extend(p.grad.clone() for p in trainer._unique_params if p.grad is not None)

    trainer.optimizer.step = capture  # type: ignore[method-assign, assignment]
    summary = trainer.train(max_steps_override=1, install_signal_handlers=False)
    return summary["last_train_loss"], grads


def _first_window(trainer: CIRYNSFTTrainer) -> list[tuple[torch.Tensor, torch.Tensor, int, bool]]:
    """Los micro-lotes que `train` usaría en el primer paso."""
    trainer._perm = trainer.rng.permutation(len(trainer.train_ds))
    return [trainer._next_micro_batch() for _ in range(trainer.sft_cfg.grad_accum_steps)]


_UNEVEN = ((8, 2), (30, 25), (14, 5), (22, 11), (9, 1), (18, 7), (26, 3), (12, 0))


@pytest.mark.parametrize("inert", [{}, {"decision_tokens": 3}])
def test_default_loss_options_keep_loss_and_gradients_identical(
    tmp_path: Path, pretrain_bin: MemmapDataset, inert: dict[str, Any]
) -> None:
    options: dict[str, Any] = {
        "memmap": pretrain_bin,
        "pretrain_replay_ratio": 0.4,
        "grad_accum_steps": 4,
        "grad_clip": 0.0,
    }
    loss, grads = _first_step(_trainer(tmp_path / "new", _dataset(*_UNEVEN), **options, **inert))

    # La fórmula de EXP-20-SFT-V3-001 a 003, escrita aparte
    ref = _trainer(tmp_path / "ref", _dataset(*_UNEVEN), **options)
    window = _first_window(ref)
    assert {replay for *_, replay in window} == {True, False}
    sft_total = sum(n for *_, n, replay in window if not replay)
    share = 1.0 - sum(replay for *_, replay in window) / len(window)
    expected = 0.0
    for x, y, n, replay in window:
        if n == 0:
            continue
        weight = 1.0 / len(window) if replay else share * n / sft_total
        out = ref.model(x, targets=y, ignore_index=IGNORE_INDEX)
        (out.loss * weight).backward()
        expected += float(out.loss.item()) * weight
    assert loss == round(expected, 6)
    for got, param in zip(grads, ref._unique_params, strict=True):
        assert param.grad is not None and torch.equal(got, param.grad)


@pytest.mark.parametrize("micro", [1, 2])
@pytest.mark.parametrize(
    ("reduction", "tokens", "weight"),
    [("example", 0, 1.0), ("token", 3, 5.0), ("example", 3, 5.0)],
)
def test_loss_options_match_a_token_by_token_reference(
    tmp_path: Path,
    pretrain_bin: MemmapDataset,
    micro: int,
    reduction: str,
    tokens: int,
    weight: float,
) -> None:
    options: dict[str, Any] = {
        "memmap": pretrain_bin,
        "pretrain_replay_ratio": 0.4,
        "micro_batch_size": micro,
        "grad_accum_steps": 6,
        "grad_clip": 0.0,
        "loss_reduction": reduction,
        "decision_tokens": tokens,
        "decision_token_weight": weight,
    }
    loss, grads = _first_step(_trainer(tmp_path / "new", _dataset(*_UNEVEN), **options))

    ref = _trainer(tmp_path / "ref", _dataset(*_UNEVEN), **options)
    window = _first_window(ref)
    replays = [(x, y) for x, y, _, replay in window if replay]
    assert 0 < len(replays) < len(window)
    pretrain = [ref.model(x, targets=y).loss / len(window) for x, y in replays]
    # Una fila por ejemplo SFT: (suma ponderada de pérdidas, suma de pesos)
    rows = []
    for x, y, _, replay in window:
        for row in range(0 if replay else len(x)):
            log_probs = ref.model(x[row : row + 1]).logits[0].log_softmax(dim=-1)
            positions = [i for i, label in enumerate(y[row].tolist()) if label != IGNORE_INDEX]
            row_weights = [weight if k < tokens else 1.0 for k in range(len(positions))]
            if positions:
                losses = [
                    -log_probs[i, y[row, i]] * w
                    for i, w in zip(positions, row_weights, strict=True)
                ]
                rows.append((torch.stack(losses).sum(), sum(row_weights)))
    if reduction == "example":
        sft = torch.stack([total / mass for total, mass in rows]).mean()
    else:
        sft = torch.stack([total for total, _ in rows]).sum() / sum(mass for _, mass in rows)
    expected = torch.stack(pretrain).sum() + sft * (1.0 - len(replays) / len(window))
    expected.backward()
    assert loss == pytest.approx(expected.item(), abs=1e-5)
    for got, param in zip(grads, ref._unique_params, strict=True):
        assert param.grad is not None
        torch.testing.assert_close(got, param.grad, rtol=1e-4, atol=1e-6)


def test_decision_tokens_restart_on_each_assistant_reply() -> None:
    tok = _load_tok()
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Soy CIRYN-1, un modelo de lenguaje."},
        {"role": "user", "content": "¿Y qué más?"},
        {"role": "assistant", "content": "Respondo en español e inglés."},
    ]
    enc = encode_chat_example(messages, tok)
    assert enc is not None
    x, y = collate_sft_batch([enc, _example(8, 1), _example(6, 0)])
    options: dict[str, Any] = {"decision_tokens": 2, "decision_token_weight": 4.0}
    weights = sft_trainer.sft_token_weights(y, SFTConfig(**options))
    assert weights is not None and weights.shape == y.shape
    starts = [i for i in range(x.shape[1]) if y[0, i] != -100 and (i == 0 or y[0, i - 1] == -100)]
    assert len(starts) == 2
    heavy = {i + k for i in starts for k in range(2)}
    assert {i for i, w in enumerate(weights[0].tolist()) if w == 4.0} == heavy
    assert (weights[0] == 1.0).sum() == enc.num_supervised_tokens - 4
    assert weights[1].sum() == 4.0  # respuesta más corta que `decision_tokens`
    assert not weights[y == IGNORE_INDEX].any()

    by_example = sft_trainer.sft_token_weights(y, SFTConfig(loss_reduction="example", **options))
    assert by_example is not None
    assert by_example.sum(dim=1).tolist() == pytest.approx([1.0, 1.0, 0.0])
    torch.testing.assert_close(by_example[0], weights[0] / weights[0].sum())


def test_loss_options_default_to_current_loss_in_existing_configs() -> None:
    configs = sorted((REPO_ROOT / "configs" / "sft").glob("*.yaml"))
    configs = [path for path in configs if "_probe_loss_" not in path.name]
    assert configs
    for path in configs:
        cfg = SFTConfig(**yaml.safe_load(path.read_text(encoding="utf-8"))["sft"])
        assert (cfg.loss_reduction, cfg.decision_tokens, cfg.decision_token_weight) == (
            "token",
            0,
            1.0,
        )
        assert sft_trainer.sft_token_weights(torch.zeros(1, 4, dtype=torch.long), cfg) is None
    with pytest.raises(ValueError, match="decision_tokens"):
        SFTConfig(decision_token_weight=2.0)


def test_probe_loss_arms_only_change_the_loss() -> None:
    def load(name: str) -> dict[str, Any]:
        path = REPO_ROOT / "configs" / "sft" / f"sft_base_50m_{name}.yaml"
        return SFTConfig(**yaml.safe_load(path.read_text(encoding="utf-8"))["sft"]).model_dump()

    base = load("v3_1")
    for arm, loss in {
        "a": {},
        "b": {"loss_reduction": "example"},
        "c": {"decision_tokens": 18, "decision_token_weight": 4.0},
    }.items():
        cfg = load(f"probe_loss_{arm}")
        assert {k: v for k, v in cfg.items() if v != base[k]} == {"eval_interval": 250, **loss}
        assert cfg["keep_last_k"] >= 3  # pasos 250, 500 y 750


def test_eval_interval_sets_the_checkpoint_steps(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, _dataset(*_UNEVEN), eval_interval=2, keep_last_k=3)
    summary = trainer.train(max_steps_override=6, install_signal_handlers=False)
    assert [row["step"] for row in summary["eval_history"]] == [0, 2, 4, 6]
    steps = sorted(path.name for path in trainer.checkpoint_root.glob("step_*"))
    assert steps == ["step_00000002", "step_00000004", "step_00000006"]


@pytest.mark.parametrize("drift", [0.36, 0.35])  # el límite es 0.35
def test_train_sft_cli_exports_only_with_a_valid_best(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    drift: float,
) -> None:
    tok = _load_tok()
    model_cfg = _TINY.model_copy(update={"vocab_size": tok.vocab_size, "max_seq_len": 64})
    set_global_seed(3)
    init_dir = tmp_path / "init"
    init_sha = CIRYNTransformer(model_cfg).save_safetensors(init_dir / "model.safetensors")
    (init_dir / "checksums.json").write_text(json.dumps({"model.safetensors": init_sha}))
    row = {
        "messages": [
            {"role": "user", "content": "¿Quién eres?"},
            {"role": "assistant", "content": "Soy CIRYN-1."},
        ]
    }
    data_dir = tmp_path / "sft"
    data_dir.mkdir()
    for name in ("train", "val_es", "val_en"):
        (data_dir / f"{name}.jsonl").write_text((json.dumps(row) + "\n") * 8, encoding="utf-8")
        tokens = np.random.default_rng(2).integers(16, tok.vocab_size, size=600, dtype=np.uint16)
        tokens.tofile(data_dir / f"{name}.bin")
    model_yaml, sft_yaml = tmp_path / "model.yaml", tmp_path / "sft.yaml"
    model_yaml.write_text(yaml.safe_dump({"model": model_cfg.model_dump(mode="json")}))
    sft_settings = {
        "init_checkpoint_dir": str(init_dir),
        "pretrain_tokenized_dir": str(data_dir),
        "sft_data_dir": str(data_dir),
        "seq_len": 64,
        "grad_accum_steps": 2,
        "epochs": 2,
        "lr_max": 5.0e-3,
        "pretrain_eval_blocks": 4,
        "max_pretrain_loss_drift": 0.35,
    }
    sft_yaml.write_text(yaml.safe_dump({"sft": sft_settings}))
    for key in ("CHECKPOINT_DIR", "EXPERIMENTS_DIR", "LOG_DIR"):
        monkeypatch.setenv(f"CIRYN_{key}", str(tmp_path / key))
    monkeypatch.setenv("CIRYN_MAX_RAM_GB", "16")
    evaluate_all = CIRYNSFTTrainer.evaluate_all
    monkeypatch.setattr(
        CIRYNSFTTrainer,
        "evaluate_all",
        lambda self: {**evaluate_all(self), "pretrain_loss_drift": drift},
    )

    spec = importlib.util.spec_from_file_location("train_sft", REPO_ROOT / "scripts/train_sft.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    argv = ["train_sft.py", "--model-config", str(model_yaml), "--config", str(sft_yaml)]
    argv += ["--experiment-id", "SFT_CLI", "--release-version", "CIRYN-1-Test-v0.0.0-sft"]
    monkeypatch.setattr("sys.argv", argv)
    assert script.main() == 0

    summary = json.loads((tmp_path / "EXPERIMENTS_DIR/SFT_CLI/summary.json").read_text("utf-8"))
    checkpoints = tmp_path / "CHECKPOINT_DIR"
    release = checkpoints / "releases" / "CIRYN-1-Test-v0.0.0-sft"
    assert summary["global_step"] == summary["total_planned_steps"] == 4
    if drift > 0.35:
        assert summary["stop_reason"] == "no_valid_checkpoint"
        assert summary["best_step"] == 0 and summary["best_eval"] is None
        assert not (checkpoints / "SFT_CLI" / "best").exists()
        assert not release.exists()
    else:
        assert summary["stop_reason"] == "completed" and summary["best_step"] > 0
        assert (release / "model.safetensors").is_file()
        # Reanudar una corrida terminada no agrega pasos ni repite la evaluación inicial
        monkeypatch.setattr("sys.argv", [*argv, "--resume", str(checkpoints / "SFT_CLI")])
        assert script.main() == 0
        path = tmp_path / "EXPERIMENTS_DIR/SFT_CLI/summary.json"
        assert json.loads(path.read_text("utf-8"))["eval_history"] == summary["eval_history"]
    capsys.readouterr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requiere una GPU CUDA")
def test_sft_trains_and_resumes_on_cuda(tmp_path: Path, pretrain_bin: MemmapDataset) -> None:
    train_ds = _dataset(*[(8 + 2 * i, 2 + i) for i in range(8)])
    options: dict[str, Any] = {
        "memmap": pretrain_bin,
        "device": "cuda",
        "pretrain_replay_ratio": 0.4,
    }
    trainer = _trainer(tmp_path / "a", train_ds, **options)
    summary = trainer.train(install_signal_handlers=False)
    assert summary["device"] == "cuda" and summary["vram_max_allocated_mb"] > 0.0
    assert all(p.is_cuda and p.dtype == torch.float32 for p in trainer.model.parameters())
    again = _trainer(tmp_path / "b", train_ds, **options)
    again.resume_from(trainer.checkpoint_root / "step_00000006")
    assert again.global_step == 6
