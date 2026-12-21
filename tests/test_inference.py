"""Pruebas unitarias e integración del motor de inferencia local CIRYN-1 (Fase 09)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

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
    apply_min_p_filter,
    apply_no_repeat_ngram_filter,
    apply_repetition_penalty,
    load_inference_bundle,
    sample_next_token,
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


@pytest.mark.parametrize(("on_disk", "hashed"), [(b"\n", b"\r\n"), (b"\r\n", b"\n")])
def test_loader_accepts_other_line_endings_and_rejects_one_byte(
    tmp_path: Path, on_disk: bytes, hashed: bytes
) -> None:
    """ADR-010: un checkpoint sellado en Windows carga en Linux y al revés."""
    import hashlib

    cfg = _tiny_model_cfg(max_seq_len=64)
    model_sha = CIRYNTransformer(cfg).save_safetensors(tmp_path / "model.safetensors")
    lf = json.dumps({"model": cfg.model_dump(mode="json")}, indent=2).encode("utf-8") + b"\n"
    disk_bytes = lf.replace(b"\n", on_disk)
    cfg_path = tmp_path / "config_resolved.json"
    cfg_path.write_bytes(disk_bytes)
    recorded = hashlib.sha256(lf.replace(b"\n", hashed)).hexdigest()
    assert recorded != hashlib.sha256(disk_bytes).hexdigest()
    (tmp_path / "checksums.json").write_text(
        json.dumps({"model.safetensors": model_sha, "config_resolved.json": recorded}),
        encoding="utf-8",
    )

    _, _, info = load_inference_bundle(tmp_path, TOK_DIR, num_threads=2)
    assert info.model_sha256 == model_sha

    # Un byte alterado, con JSON todavía válido, se sigue rechazando.
    tampered = disk_bytes.replace(b'"max_seq_len": 64', b'"max_seq_len": 65')
    assert len(tampered) == len(disk_bytes) and tampered != disk_bytes
    cfg_path.write_bytes(tampered)
    with pytest.raises(ValueError, match="Corrupción SHA-256 detectada en config_resolved"):
        load_inference_bundle(tmp_path, TOK_DIR, num_threads=2)


@pytest.mark.skipif(torch.cuda.is_available(), reason="Comprueba el error cuando no hay GPU")
def test_loader_rejects_cuda_without_gpu(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no hay GPU"):
        load_inference_bundle(tmp_path, TOK_DIR, device="cuda")


def test_generator_keeps_tensors_on_model_device(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _make_tiny_generator()
    devices: set[str] = set()
    original = gen.model.forward

    def spy(input_ids: torch.Tensor, **kwargs: Any) -> Any:
        devices.add(input_ids.device.type)
        return original(input_ids, **kwargs)

    monkeypatch.setattr(gen.model, "forward", spy)
    prompt = gen.tokenizer.encode("Hola")
    chunks = list(gen.stream_tokens(prompt, GenerationParams(max_new_tokens=5, temperature=0.0)))
    assert devices == {"cpu"}
    assert chunks[-1].is_final


def test_min_p_filter_math_and_safeguards() -> None:
    # Logits con probs aproximadas: [0.644, 0.237, 0.087, 0.032]
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])

    # 1. min_p = 0.0 devuelve exactamente los logits originales
    assert torch.equal(apply_min_p_filter(logits, 0.0), logits)

    # 2. min_p = 0.20 -> umbral ~0.129 -> conserva índices 0 y 1, bloquea 2 y 3
    filtered = apply_min_p_filter(logits, 0.20)
    assert not torch.isneginf(filtered[0])
    assert not torch.isneginf(filtered[1])
    assert torch.isneginf(filtered[2])
    assert torch.isneginf(filtered[3])

    # 3. min_p = 1.0 conserva estrictamente el argmax (sin NaN / sin vector 100% -inf)
    strict = apply_min_p_filter(logits, 1.0)
    assert not torch.isneginf(strict[0])
    assert bool(torch.isneginf(strict[1:]).all().item())
    probs = torch.softmax(strict, dim=-1)
    assert not bool(torch.isnan(probs).any().item())
    assert probs[0].item() == pytest.approx(1.0)

    # 4. Integración en sample_next_token: con min_p=1.0 y T>0 siempre elige argmax
    rng = torch.Generator(device="cpu").manual_seed(99)
    for _ in range(10):
        assert sample_next_token(logits, temperature=1.2, min_p=1.0, generator=rng) == 0

    # 5. Validación de rango
    with pytest.raises(ValueError, match="min_p"):
        apply_min_p_filter(logits, 1.2)
    with pytest.raises(ValueError, match="min_p"):
        GenerationParams(min_p=-0.05)


def test_system_prefix_kv_cache_exact_parity_and_immutability() -> None:
    gen = _make_tiny_generator(max_seq_len=128)
    warmed = gen.warm_system_prefix_cache()
    assert set(warmed.keys()) == {"es", "en"}
    assert gen.prefix_cache_size == 2

    # Instantánea de referencia de los tensores KV cacheados para comprobar inmutabilidad
    es_prefix = gen._encode_system_prefix(gen.chat_manager.system_prompt_es)
    cached_before = [
        (k.clone(), v.clone()) for k, v in gen._get_or_compute_prefix_kv(es_prefix)
    ]

    params_greedy = GenerationParams(
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        use_cache=True,
    )
    params_minp = GenerationParams(
        max_new_tokens=16,
        temperature=0.5,
        top_k=20,
        top_p=0.85,
        min_p=0.08,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        seed=77,
        use_cache=True,
    )

    # 1. Paridad exacta de tokens generados (ES, EN y system prompt personalizado)
    for lang, turns, p in (
        ("es", [ChatTurn(role="user", content="¿Cuál es la capital de Francia?")], params_greedy),
        ("en", [ChatTurn(role="user", content="What is the capital of France?")], params_minp),
        (
            "es",
            [
                ChatTurn(role="system", content="Prompt de sistema personalizado breve."),
                ChatTurn(role="user", content="Hola mundo."),
            ],
            params_minp,
        ),
    ):
        res_cached = gen.generate_chat(turns, p, language=lang, use_prefix_cache=True)
        res_plain = gen.generate_chat(turns, p, language=lang, use_prefix_cache=False)
        assert res_cached.token_ids == res_plain.token_ids
        assert res_cached.reply == res_plain.reply
        assert res_cached.finish_reason == res_plain.finish_reason

    # 2. Paridad de logits directa (atol=1e-5) al continuar desde el prefijo cacheado
    prep = gen.chat_manager.prepare(
        [ChatTurn(role="user", content="Prueba exacta de logits con prefijo.")],
        max_new_tokens=16,
        language="es",
    )
    with torch.inference_mode():
        full_out = gen.model(torch.tensor([prep.prompt_ids], dtype=torch.long), use_cache=False)
        cached_kv = gen._get_or_compute_prefix_kv(es_prefix)
        suffix_ids = prep.prompt_ids[len(es_prefix) :]
        part_out = gen.model(
            torch.tensor([suffix_ids], dtype=torch.long),
            past_key_values=cached_kv,
            use_cache=True,
        )
        max_diff = float(
            (full_out.logits[:, -1, :] - part_out.logits[:, -1, :]).abs().max().item()
        )
        assert max_diff < 1e-5

    # 3. 20 turnos consecutivos no mutan el caché compartido ni desbordan el límite de entradas
    for i in range(20):
        gen.generate_chat(
            [ChatTurn(role="user", content=f"Consulta de inmutabilidad {i}")],
            params_minp,
            language="es" if i % 2 == 0 else "en",
            use_prefix_cache=True,
        )
    cached_after = gen._get_or_compute_prefix_kv(es_prefix)
    for (k_before, v_before), (k_after, v_after) in zip(cached_before, cached_after, strict=True):
        assert torch.equal(k_before, k_after)
        assert torch.equal(v_before, v_after)
    assert gen.prefix_cache_size <= 4


def test_grounded_rag_decoding_prefix_and_no_prompt_penalty() -> None:
    gen = _make_tiny_generator(max_seq_len=128)
    gen.warm_system_prefix_cache()
    params = GenerationParams(
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.25,
        no_repeat_ngram_size=4,
        use_cache=True,
    )
    rag_turns = [
        ChatTurn(
            role="user",
            content="[Contexto local]\nLa capital de Francia es París.\n[/Contexto local]\n\n"
            "Pregunta: ¿Cuál es la capital de Francia?",
        )
    ]

    # 1. Prefijo de apertura exacto preservado en modo síncrono y streaming + paridad KV-cache
    res_cached = gen.generate_chat(
        rag_turns,
        params,
        language="es",
        use_prefix_cache=True,
        assistant_prefix="Según el contexto:",
    )
    res_plain = gen.generate_chat(
        rag_turns,
        params,
        language="es",
        use_prefix_cache=False,
        assistant_prefix="Según el contexto:",
    )
    assert res_cached.reply.startswith("Según el contexto:")
    assert res_cached.token_ids == res_plain.token_ids
    assert res_cached.reply == res_plain.reply

    streamed = "".join(
        ch.text_delta
        for ch in gen.stream_chat(
            rag_turns,
            params,
            language="es",
            use_prefix_cache=True,
            assistant_prefix="Según el contexto:",
        )
    )
    assert streamed == res_cached.reply

    # 2. En turnos con [Contexto local], penalize_prompt=False no penaliza tokens del contexto
    target_tok = 42
    logits = torch.zeros(gen.model.config.vocab_size)
    logits[target_tok] = 2.0
    logits[43] = 1.8
    chosen_no_prompt_pen = gen._select_next_token(
        logits,
        context_ids=[target_tok],
        generated_ids=[],
        params=params,
        rng=None,
        penalize_prompt=False,
    )
    chosen_with_prompt_pen = gen._select_next_token(
        logits,
        context_ids=[target_tok],
        generated_ids=[],
        params=params,
        rng=None,
        penalize_prompt=True,
    )
    assert chosen_no_prompt_pen == target_tok
    assert chosen_with_prompt_pen == 43
