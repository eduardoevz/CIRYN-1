"""Pruebas unitarias matemáticas y de regresión del módulo de evaluación (Fase 07)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ciryn.config import ModelConfig
from ciryn.evaluation import (
    SplitPerplexityResult,
    apply_repetition_penalty,
    compute_bilingual_gap,
    compute_distinct_n,
    compute_logits_cross_entropy,
    compute_ngram_repetition,
    compute_perplexity_from_loss,
    evaluate_memmap_perplexity,
    generate_text,
    sample_next_token,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import MemmapDataset
from ciryn.utils import set_global_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def needs_data(*modules: str) -> pytest.MarkDecorator:
    """Salta la prueba si falta algún paquete del extra opcional `data`."""
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason="requiere extra `data`")


def test_perplexity_uniform_and_confident_logits_exact() -> None:
    vocab_size = 512
    batch_size = 2
    seq_len = 16
    uniform_logits = torch.zeros(batch_size, seq_len, vocab_size, dtype=torch.float32)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)

    loss = compute_logits_cross_entropy(uniform_logits, targets)
    ppl = compute_perplexity_from_loss(loss)

    assert math.isclose(loss, math.log(vocab_size), rel_tol=1e-5)
    assert math.isclose(ppl, float(vocab_size), rel_tol=1e-5)

    # Logits altamente confiados en la clase correcta -> loss ~ 0, PPL ~ 1.0
    confident = torch.full((batch_size, seq_len, vocab_size), -20.0, dtype=torch.float32)
    confident.scatter_(2, targets.unsqueeze(-1), 20.0)
    low_loss = compute_logits_cross_entropy(confident, targets)
    assert low_loss < 1e-6
    assert math.isclose(compute_perplexity_from_loss(low_loss), 1.0, rel_tol=1e-5)


def test_ngram_repetition_and_distinct_metrics_exact() -> None:
    # Secuencia constante: 5 tokens -> 4 bigramas iguales -> unique=1/4 -> rep-2=0.75
    const_seq = [7, 7, 7, 7, 7]
    assert math.isclose(compute_ngram_repetition(const_seq, 2), 0.75, rel_tol=1e-9)
    assert math.isclose(compute_ngram_repetition(const_seq, 3), 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(compute_distinct_n(const_seq, 1), 0.20, rel_tol=1e-9)
    assert math.isclose(compute_distinct_n(const_seq, 2), 0.25, rel_tol=1e-9)

    # Secuencia sin repeticiones
    unique_seq = [1, 2, 3, 4, 5]
    assert compute_ngram_repetition(unique_seq, 2) == 0.0
    assert compute_ngram_repetition(unique_seq, 4) == 0.0
    assert compute_distinct_n(unique_seq, 1) == 1.0
    assert compute_distinct_n(unique_seq, 2) == 1.0

    # Secuencia más corta que n
    assert compute_ngram_repetition([1, 2], 3) == 0.0
    assert compute_distinct_n([1, 2], 3) == 0.0


def test_evaluate_memmap_perplexity_preserves_eval_and_no_grad(tmp_path: Path) -> None:
    cfg = ModelConfig(
        name="CIRYN-Eval-Tiny",
        vocab_size=256,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        dropout=0.1,
    )
    set_global_seed(42)
    model = CIRYNTransformer(cfg)
    model.train()  # Verificar que restaura el estado previo y usa eval() internamente

    weights_before = [p.detach().clone() for p in model.parameters()]
    rng = np.random.default_rng(123)
    bin_path = tmp_path / "test_synth.bin"
    rng.integers(0, 256, size=1024, dtype=np.uint16).tofile(bin_path)

    with MemmapDataset(bin_path, seq_len=16) as ds:
        res1 = evaluate_memmap_perplexity(
            model, ds, split_name="test_synth.bin", language="es", batch_size=2, max_blocks=8
        )
        res2 = evaluate_memmap_perplexity(
            model, ds, split_name="test_synth.bin", language="es", batch_size=2, max_blocks=8
        )

    # Determinismo exacto (dropout desactivado en eval()) y sin gradientes ni cambios de peso
    assert model.training is True
    assert res1.loss == res2.loss
    assert res1.ppl == res2.ppl
    assert res1.blocks_evaluated == 8
    assert res1.tokens_evaluated == 8 * 16
    for p, before in zip(model.parameters(), weights_before, strict=True):
        assert p.grad is None
        assert torch.equal(p, before)


def test_bilingual_gap_calculation() -> None:
    es = SplitPerplexityResult(
        "test_es.bin",
        "es",
        3.8,
        0.01,
        0.02,
        44.7,
        43.8,
        45.6,
        5.48,
        1000,
        2,
        1000,
        100.0,
        1.0,
        1000.0,
    )
    en = SplitPerplexityResult(
        "test_en.bin",
        "en",
        4.0,
        0.01,
        0.02,
        54.6,
        53.5,
        55.7,
        5.77,
        1000,
        2,
        1000,
        100.0,
        1.0,
        1000.0,
    )
    gap = compute_bilingual_gap(es, en)
    assert math.isclose(gap["delta_loss_es_minus_en"], -0.2, abs_tol=1e-6)
    assert math.isclose(gap["ppl_ratio_es_over_en"], 44.7 / 54.6, abs_tol=1e-4)


def test_repetition_penalty_and_deterministic_sampling() -> None:
    logits = torch.tensor([2.0, -2.0, 1.0, 0.5], dtype=torch.float32)
    penalized = apply_repetition_penalty(logits, seen_token_ids=[0, 1], penalty=2.0)
    assert math.isclose(float(penalized[0].item()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(penalized[1].item()), -4.0, rel_tol=1e-6)
    assert math.isclose(float(penalized[2].item()), 1.0, rel_tol=1e-6)

    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    t1 = sample_next_token(logits, temperature=0.8, top_k=3, top_p=0.9, generator=g1)
    t2 = sample_next_token(logits, temperature=0.8, top_k=3, top_p=0.9, generator=g2)
    assert t1 == t2


@needs_data("fast_langdetect")
def test_generate_text_kv_cache_parity_and_determinism() -> None:
    tok_dir = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    if not tok_dir.exists():
        pytest.skip("Tokenizador CIRYN-Tok-v1 no encontrado.")
    tokenizer = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
    cfg = ModelConfig(
        name="CIRYN-Gen-Tiny",
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        max_seq_len=64,
        dropout=0.0,
    )
    set_global_seed(99)
    model = CIRYNTransformer(cfg)

    s_kv, ids_kv = generate_text(
        model, tokenizer, "Hola mundo", max_new_tokens=12, temperature=0.0, use_cache=True
    )
    s_no_kv, ids_no_kv = generate_text(
        model, tokenizer, "Hola mundo", max_new_tokens=12, temperature=0.0, use_cache=False
    )
    assert ids_kv == ids_no_kv
    assert s_kv.continuation == s_no_kv.continuation

    # Muestreo reproducible con semilla fija
    _, ids_s1 = generate_text(
        model,
        tokenizer,
        "Hola mundo",
        max_new_tokens=12,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        seed=1234,
        use_cache=True,
    )
    _, ids_s2 = generate_text(
        model,
        tokenizer,
        "Hola mundo",
        max_new_tokens=12,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        seed=1234,
        use_cache=True,
    )
    assert ids_s1 == ids_s2


def test_format_rag_context_prompt_and_factual_eval_helpers() -> None:
    from ciryn.evaluation import (
        answer_matches_expected,
        detect_false_refusals,
        evaluate_factual_suite,
        is_abstention_response,
        load_factual_eval_suite,
        normalize_eval_text,
    )
    from ciryn.inference import (
        RAG_CONTEXT_CLOSE_EN,
        RAG_CONTEXT_CLOSE_ES,
        RAG_CONTEXT_OPEN_EN,
        RAG_CONTEXT_OPEN_ES,
        CIRYNGenerator,
        GenerationParams,
        LoadedReleaseInfo,
        format_rag_context_prompt,
    )

    es_p = format_rag_context_prompt("¿Dónde está?", "Está en Valdivia.", language="es")
    assert es_p.startswith(RAG_CONTEXT_OPEN_ES)
    assert RAG_CONTEXT_CLOSE_ES in es_p and "Pregunta: ¿Dónde está?" in es_p
    en_p = format_rag_context_prompt("Where is it?", "It is in Oslo.", language="en")
    assert en_p.startswith(RAG_CONTEXT_OPEN_EN)
    assert RAG_CONTEXT_CLOSE_EN in en_p and "Question: Where is it?" in en_p
    assert format_rag_context_prompt("Solo pregunta", "   ", language="es") == "Solo pregunta"

    # Abstención determinista ES/EN sin falsos positivos en verbos reflexivos ("no se ven")
    assert is_abstention_response("El contexto proporcionado no contiene esa información.", "es")
    assert is_abstention_response("No sé con certeza ese dato.", "es")
    assert is_abstention_response("The provided context does not mention that detail.", "en")
    assert not is_abstention_response(
        "Un microscopio amplía objetos que no se ven a simple vista.", "es"
    )
    assert not is_abstention_response("The capital of France is Paris.", "en")

    assert answer_matches_expected("Según el contexto, París es la capital.", ["paris"])
    assert not answer_matches_expected("La respuesta es Berlín.", ["paris"])
    assert normalize_eval_text("  París   Órbita ") == "paris orbita"

    fr = detect_false_refusals(
        [
            {
                "id": "qa1",
                "category": "simple_qa",
                "expected_lang": "es",
                "reply": "El agua es H2O.",
            },
            {
                "id": "qa2",
                "category": "simple_qa",
                "expected_lang": "es",
                "reply": "No lo sé y prefiero no inventar.",
            },
            {
                "id": "amb1",
                "category": "ambiguous",
                "expected_lang": "es",
                "reply": "No tengo acceso en tiempo real.",
            },
        ]
    )
    assert fr["eligible_count"] == 2
    assert fr["false_refusal_count"] == 1
    assert fr["false_refusal_rate"] == 0.5

    # Mini ejecución sintética de evaluate_factual_suite con CIRYNGenerator
    tok_dir = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    if tok_dir.exists():
        tok = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
        cfg = ModelConfig(
            name="CIRYN-Fact-Tiny",
            vocab_size=tok.vocab_size,
            n_layers=2,
            d_model=64,
            n_heads=4,
            n_kv_heads=4,
            d_ff=128,
            max_seq_len=128,
            dropout=0.0,
        )
        set_global_seed(14)
        fake_info = LoadedReleaseInfo(
            release_version="CIRYN-Fact-Tiny",
            stage="test",
            model_name=cfg.name,
            parameters=cfg.expected_parameters(),
            max_seq_len=cfg.max_seq_len,
            vocab_size=cfg.vocab_size,
            model_sha256="0" * 64,
            model_size_bytes=1024,
            tokenizer_version="1.0.0",
            tokenizer_sha256="0" * 64,
            release_dir=str(REPO_ROOT),
            load_seconds=0.01,
            device="cpu",
            dtype="float32",
            num_threads=2,
        )
        gen = CIRYNGenerator(
            CIRYNTransformer(cfg),
            tok,
            fake_info,
            system_prompt_es="Eres CIRYN-1.",
            system_prompt_en="You are CIRYN-1.",
            use_prefix_cache=True,
        )
        suite = load_factual_eval_suite(REPO_ROOT / "configs" / "eval" / "factual_rag_eval_v1.yaml")
        mini_suite = {**suite, "prompts": suite["prompts"][:2]}
        out = evaluate_factual_suite(
            gen,
            mini_suite,
            model_label="tiny_test",
            params_override=GenerationParams(
                max_new_tokens=6,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                seed=14,
            ),
        )
        assert out["overall"]["count"] == 2
        assert "extractive_exact_or_contains_rate" in out["overall"]


def test_factual_rag_eval_v1_contract_and_zero_overlap_with_curated() -> None:
    import json

    from ciryn.evaluation import load_chat_eval_suite, load_factual_eval_suite, normalize_eval_text

    f_suite = load_factual_eval_suite(REPO_ROOT / "configs" / "eval" / "factual_rag_eval_v1.yaml")
    c_suite = load_chat_eval_suite(REPO_ROOT / "configs" / "eval" / "chat_eval_v1.yaml")
    prompts = f_suite["prompts"]
    assert len(prompts) == 40
    assert sum(1 for p in prompts if p["expected_lang"] == "es") == 20
    assert sum(1 for p in prompts if p["expected_lang"] == "en") == 20
    for cat in (
        "extractive_with_context",
        "unanswerable_abstention",
        "basic_world_facts",
        "language_switch_strict",
    ):
        assert sum(1 for p in prompts if p["category"] == cat) == 10

    eval_blocked = {normalize_eval_text(str(p["question"])) for p in prompts}
    chat_users = {
        normalize_eval_text(str(m["content"]))
        for item in c_suite["prompts"]
        for m in item["messages"]
        if m["role"] == "user"
    }
    assert eval_blocked.isdisjoint(chat_users)

    for rel in (
        "data_curated/ciryn_abstention_es_en.jsonl",
        "data_curated/ciryn_basics_and_switch_es_en.jsonl",
    ):
        path = REPO_ROOT / rel
        assert path.exists()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            u = str(rec["messages"][1]["content"])
            assert normalize_eval_text(u) not in eval_blocked
            assert normalize_eval_text(u) not in chat_users
