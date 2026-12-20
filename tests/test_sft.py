"""Pruebas unitarias e integración del ajuste conversacional SFT (Fase 08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from ciryn.config import HardwareConfig, ModelConfig, SFTConfig, load_project_config
from ciryn.data.sft_dataset import (
    IGNORE_INDEX,
    SFTDataset,
    collate_sft_batch,
    encode_chat_example,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import CIRYNSFTTrainer, ExperimentTracker, compute_file_sha256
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
