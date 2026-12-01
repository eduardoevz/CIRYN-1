"""Pruebas unitarias e integración del motor de inferencia local CIRYN-1 (Fase 09)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import torch

from ciryn.config import InferenceConfig, ModelConfig, ProjectConfig, load_project_config
from ciryn.evaluation.generation_metrics import compute_ngram_repetition
from ciryn.inference import (
    ChatContextManager,
    ChatTurn,
    CIRYNGenerator,
    GenerationParams,
    LoadedReleaseInfo,
    apply_no_repeat_ngram_filter,
    apply_repetition_penalty,
    load_inference_bundle,
)
from ciryn.inference.generator import _IncrementalUTF8Decoder
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import compute_file_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"


def _tiny_model_cfg(*, max_seq_len: int = 128) -> ModelConfig:
    return ModelConfig(
        name="CIRYN-1-TestTiny",
        vocab_size=16384,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )


def _make_tiny_generator(max_seq_len: int = 128) -> CIRYNGenerator:
    torch.manual_seed(7)
    tok = CIRYNTokenizer.from_dir(TOK_DIR, verify_checksum=True)
    cfg = _tiny_model_cfg(max_seq_len=max_seq_len)
    model = CIRYNTransformer(cfg)
    model.eval()
    info = LoadedReleaseInfo(
        release_version="CIRYN-1-tiny-v0.0.0-test",
        stage="test",
        model_name=cfg.name,
        parameters=cfg.expected_parameters(),
        max_seq_len=cfg.max_seq_len,
        vocab_size=cfg.vocab_size,
        model_sha256="0" * 64,
        model_size_bytes=1024,
        tokenizer_version="CIRYN-Tok-v1",
        tokenizer_sha256="1" * 64,
        release_dir="memory",
        load_seconds=0.01,
        device="cpu",
        dtype="float32",
        num_threads=2,
    )
    return CIRYNGenerator(
        model,
        tok,
        info,
        system_prompt_es="Eres CIRYN-1 de prueba en español.",
        system_prompt_en="You are test CIRYN-1 in English.",
    )


def test_inference_config_loads_and_cross_validates() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "small_10m.yaml",
            REPO_ROOT / "configs" / "infer" / "default.yaml",
        ),
        env_file=REPO_ROOT / ".env",
        resolve_root=REPO_ROOT,
    )
    assert cfg.inference is not None
    assert cfg.inference.no_repeat_ngram_size == 4
    assert cfg.inference.host == "127.0.0.1"
    assert cfg.inference.max_concurrent_generations == 1

    with pytest.raises(ValueError, match="max_new_tokens"):
        ProjectConfig(
            model=_tiny_model_cfg(max_seq_len=64),
            inference=InferenceConfig(max_new_tokens=64),
        )


def test_kv_cache_exact_token_and_logit_parity() -> None:
    gen = _make_tiny_generator(max_seq_len=128)
    prompt = gen.tokenizer.encode("Hola CIRYN-1, prueba de paridad KV-cache.")

    # 1. Paridad numérica de logits paso a paso (atol=1e-5)
    with torch.inference_mode():
        full_ids = torch.tensor([prompt], dtype=torch.long)
        out_full = gen.model(full_ids, use_cache=False)
        out_prefill = gen.model(full_ids[:, :-1], use_cache=True)
        out_step = gen.model(
            full_ids[:, -1:], past_key_values=out_prefill.past_key_values, use_cache=True
        )
        max_diff = float((out_full.logits[:, -1, :] - out_step.logits[:, -1, :]).abs().max().item())
        assert max_diff < 1e-5

    # 2. Paridad exacta de tokens generados por CIRYNGenerator (cache vs no-cache)
    p_kv = GenerationParams(
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        seed=42,
        use_cache=True,
    )
    p_no_kv = GenerationParams(**{**p_kv.to_dict(), "use_cache": False})
    ids_kv = [c.token_id for c in gen.stream_tokens(prompt, p_kv) if c.token_id is not None]
    ids_no_kv = [c.token_id for c in gen.stream_tokens(prompt, p_no_kv) if c.token_id is not None]
    assert ids_kv == ids_no_kv
    assert len(ids_kv) > 0


def test_deterministic_greedy_and_seeded_sampling() -> None:
    gen = _make_tiny_generator(max_seq_len=128)
    turns = [ChatTurn(role="user", content="Hola")]

    greedy = GenerationParams(max_new_tokens=12, temperature=0.0, no_repeat_ngram_size=0)
    r1 = gen.generate_chat(turns, greedy, language="es")
    r2 = gen.generate_chat(turns, greedy, language="es")
    assert r1.token_ids == r2.token_ids

    sampled_a = GenerationParams(
        max_new_tokens=16, temperature=0.9, top_k=40, top_p=0.9, seed=1234
    )
    sampled_b = GenerationParams(
        max_new_tokens=16, temperature=0.9, top_k=40, top_p=0.9, seed=5678
    )
    s1 = gen.generate_chat(turns, sampled_a, language="es")
    s2 = gen.generate_chat(turns, sampled_a, language="es")
    s3 = gen.generate_chat(turns, sampled_b, language="es")
    assert s1.token_ids == s2.token_ids
    assert s1.token_ids != s3.token_ids


def test_repetition_penalty_and_no_repeat_ngram() -> None:
    # 1. Penalización CTRL sobre logits positivos y negativos
    logits = torch.tensor([2.0, -2.0, 1.0, 0.5])
    penalized = apply_repetition_penalty(logits, seen_token_ids=[0, 1], penalty=2.0)
    assert penalized[0].item() == pytest.approx(1.0)
    assert penalized[1].item() == pytest.approx(-4.0)
    assert penalized[2].item() == pytest.approx(1.0)

    # 2. Bloqueo exacto de 3-grama repetido
    logits2 = torch.tensor([1.0, 5.0, 9.0, 2.0, 3.0])
    # Historial ya contiene (1, 2, 3); prefijo actual termina en (1, 2) -> debe bloquear token 3
    filtered = apply_no_repeat_ngram_filter(logits2, generated_ids=[1, 2, 3, 4, 1, 2], ngram_size=3)
    assert torch.isneginf(filtered[3])
    assert filtered[2].item() == pytest.approx(9.0)

    # 3. Salvaguarda si todos los tokens quedaran bloqueados (sin NaN)
    tiny_logits = torch.tensor([1.0, 2.0])
    safe = apply_no_repeat_ngram_filter(tiny_logits, generated_ids=[0, 0, 0, 1, 0], ngram_size=2)
    assert not bool(torch.isneginf(safe).all().item())

    # 4. Generación real con no_repeat_ngram_size=4 garantiza 0 repetición de 4-gramas
    gen = _make_tiny_generator(max_seq_len=128)
    res = gen.generate_chat(
        [ChatTurn(role="user", content="Repite esto")],
        GenerationParams(
            max_new_tokens=24, temperature=0.0, repetition_penalty=1.0, no_repeat_ngram_size=4
        ),
    )
    assert compute_ngram_repetition(res.token_ids, 4) == 0.0


def test_stop_conditions_im_end_eos_length_and_cancel() -> None:
    gen = _make_tiny_generator(max_seq_len=128)
    prompt = [gen.tokenizer.bos_id, 50, 60]

    # 1. Cancelación cooperativa inmediata
    cancel = threading.Event()
    chunks = []
    for ch in gen.stream_tokens(
        prompt, GenerationParams(max_new_tokens=30, temperature=0.0), cancel_event=cancel
    ):
        chunks.append(ch)
        if not ch.is_final and ch.index == 2:
            cancel.set()
    assert chunks[-1].is_final is True
    assert chunks[-1].finish_reason == "aborted"
    assert chunks[-1].generated_tokens == 3

    # 2. Parada exacta por <|im_end|> forzando su logit dominante
    orig_forward = gen.model.forward

    def _force_token_forward(target_id: int, stop_after: int):  # type: ignore[no-untyped-def]
        state = {"step": 0}

        def _wrapped(*args, **kwargs):  # type: ignore[no-untyped-def]
            out = orig_forward(*args, **kwargs)
            logits = torch.full_like(out.logits, -50.0)
            chosen = target_id if state["step"] >= stop_after else 42 + state["step"]
            logits[:, -1, chosen] = 50.0
            state["step"] += 1
            return type(out)(logits=logits, loss=out.loss, past_key_values=out.past_key_values)

        return _wrapped

    gen.model.forward = _force_token_forward(gen.tokenizer.im_end_id, stop_after=2)  # type: ignore[method-assign]
    r_im = gen.generate_chat(
        [ChatTurn(role="user", content="Hola")],
        GenerationParams(max_new_tokens=16, temperature=0.0, repetition_penalty=1.0),
    )
    assert r_im.finish_reason == "im_end"
    assert r_im.generated_tokens == 3  # 2 tokens visibles + <|im_end|>

    gen.model.forward = _force_token_forward(gen.tokenizer.eos_id, stop_after=1)  # type: ignore[method-assign]
    r_eos = gen.generate_chat(
        [ChatTurn(role="user", content="Hola")],
        GenerationParams(max_new_tokens=16, temperature=0.0, repetition_penalty=1.0),
    )
    assert r_eos.finish_reason == "eos"
    assert r_eos.generated_tokens == 2

    gen.model.forward = _force_token_forward(100, stop_after=999)  # type: ignore[method-assign]
    r_len = gen.generate_chat(
        [ChatTurn(role="user", content="Hola")],
        GenerationParams(
            max_new_tokens=5, temperature=0.0, repetition_penalty=1.0, no_repeat_ngram_size=0
        ),
    )
    assert r_len.finish_reason == "length"
    assert r_len.generated_tokens == 5


def test_incremental_utf8_decoder_preserves_spanish_multibyte() -> None:
    tok = CIRYNTokenizer.from_dir(TOK_DIR, verify_checksum=True)
    text = "¿Cómo está el niño en España? ¡Pingüino, acción, música y ñandú — 100%!"
    ids = tok.encode(text)
    dec = _IncrementalUTF8Decoder(tok)
    deltas = [dec.push(tid) for tid in ids]
    tail = dec.flush()
    deltas.append(tail)
    for d in deltas:
        assert "\ufffd" not in d
    assert "".join(deltas) == text


def test_chat_context_manager_truncation_preserves_system_and_latest_user() -> None:
    tok = CIRYNTokenizer.from_dir(TOK_DIR, verify_checksum=True)
    mgr = ChatContextManager(
        tok,
        max_seq_len=128,
        system_prompt_es="Eres CIRYN-1.",
        system_prompt_en="You are CIRYN-1.",
    )
    turns: list[ChatTurn] = []
    for i in range(12):
        turns.append(ChatTurn(role="user", content=f"Pregunta histórica número {i} sobre ciencia."))
        turns.append(
            ChatTurn(role="assistant", content=f"Respuesta detallada número {i} en español.")
        )
    turns.append(ChatTurn(role="user", content="Pregunta actual final."))

    prep = mgr.prepare(turns, max_new_tokens=32, language="es")
    assert prep.kept_messages[0].role == "system"
    assert prep.kept_messages[-1].content == "Pregunta actual final."
    assert prep.truncated_turns > 0
    assert len(prep.prompt_ids) + prep.effective_max_new_tokens <= 128
    assert prep.prompt_text.endswith("<|im_start|><|assistant|>\n")

    # Caso extremo: un único mensaje de usuario gigantesco > max_seq_len
    huge_user = ChatTurn(role="user", content="palabra " * 250)
    prep_huge = mgr.prepare([huge_user], max_new_tokens=32, language="es")
    assert prep_huge.user_message_truncated is True
    assert len(prep_huge.prompt_ids) < 128
    assert prep_huge.effective_max_new_tokens >= 1
    assert prep_huge.prompt_text.endswith("<|im_start|><|assistant|>\n")


def test_loader_detects_one_byte_corruption_and_loads_valid_release(tmp_path: Path) -> None:
    cfg = _tiny_model_cfg(max_seq_len=64)
    model = CIRYNTransformer(cfg)
    rel_dir = tmp_path / "CIRYN-1-tiny-v0.0.1-test"
    rel_dir.mkdir()
    model_sha = model.save_safetensors(rel_dir / "model.safetensors")
    cfg_resolved = rel_dir / "config_resolved.json"
    cfg_resolved.write_text(json.dumps({"model": cfg.model_dump(mode="json")}), encoding="utf-8")
    manifest = rel_dir / "manifest.json"
    manifest.write_text(
        json.dumps({"release_version": "CIRYN-1-tiny-v0.0.1-test", "stage": "test"}),
        encoding="utf-8",
    )
    checks = {
        "model.safetensors": model_sha,
        "config_resolved.json": compute_file_sha256(cfg_resolved),
        "manifest.json": compute_file_sha256(manifest),
    }
    (rel_dir / "checksums.json").write_text(json.dumps(checks), encoding="utf-8")

    loaded_model, loaded_tok, info = load_inference_bundle(
        rel_dir, TOK_DIR, verify_checksums=True, num_threads=2
    )
    assert info.release_version == "CIRYN-1-tiny-v0.0.1-test"
    assert info.model_sha256 == model_sha
    assert loaded_tok.vocab_size == 16384
    assert not loaded_model.training

    # Corromper 1 byte en model.safetensors -> debe fallar verificación SHA-256
    raw = bytearray((rel_dir / "model.safetensors").read_bytes())
    raw[-1] ^= 0xFF
    (rel_dir / "model.safetensors").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Corrupción SHA-256"):
        load_inference_bundle(rel_dir, TOK_DIR, verify_checksums=True, num_threads=2)
