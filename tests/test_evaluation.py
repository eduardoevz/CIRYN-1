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


# --- Fase 18: evaluador estricto, Wilson al 95 % y sellado de CIRYN-Eval-Blind-v1 ---------


def test_answer_matches_strict_rejects_naive_substrings() -> None:
    from ciryn.evaluation import answer_matches_expected, answer_matches_strict

    # El evaluador ingenuo `in` de v1 da estos falsos positivos; el estricto no.
    assert answer_matches_expected("Me gusta el helado", ["la"])
    assert not answer_matches_strict("Me gusta el helado", ["la"])
    assert not answer_matches_strict("La respuesta es 14.", ["4"])
    assert not answer_matches_strict("Todo está bueno", ["no"])
    assert not answer_matches_strict("Pi vale 3.14", ["3"])
    assert not answer_matches_strict("Son 4,5 kilos", ["4"])
    assert not answer_matches_strict("", ["4"])
    assert not answer_matches_strict("La respuesta es 4.", ["", "  "])


def test_answer_matches_strict_accepts_legitimate_answers() -> None:
    from ciryn.evaluation import answer_matches_strict

    assert answer_matches_strict("París.", ["Paris"])
    assert answer_matches_strict("La capital de Francia es PARIS", ["París"])
    assert answer_matches_strict("La respuesta es 4.", ["4"])
    assert answer_matches_strict("No, no lo es.", ["no"])
    assert answer_matches_strict("Fue en 1492, según el texto.", ["1492"])
    assert answer_matches_strict("El océano Pacífico es el mayor.", ["océano pacífico"])
    assert answer_matches_strict("Respuesta: Berlín", ["Madrid", "berlin"])


def test_answer_matches_strict_exact_mode() -> None:
    from ciryn.evaluation import answer_matches_strict

    assert answer_matches_strict("  París. ", ["paris"], mode="exact")
    assert answer_matches_strict("¿4?", ["4"], mode="exact")
    assert not answer_matches_strict("La respuesta es 4.", ["4"], mode="exact")
    assert not answer_matches_strict("París, Francia", ["París"], mode="exact")
    with pytest.raises(ValueError):
        answer_matches_strict("4", ["4"], mode="fuzzy")  # type: ignore[arg-type]


def test_wilson_confidence_interval_known_values() -> None:
    from ciryn.evaluation import wilson_confidence_interval

    assert wilson_confidence_interval(0, 0) == {
        "rate": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "successes": 0,
        "total": 0,
    }
    # Valores de referencia de Wilson con z = 1.96 (Newcombe 1998, método 3).
    zero = wilson_confidence_interval(0, 10)
    assert zero["rate"] == 0.0
    assert zero["ci_low"] == 0.0
    assert zero["ci_high"] == pytest.approx(0.277533, abs=1e-6)
    half = wilson_confidence_interval(5, 10)
    assert half["rate"] == 0.5
    assert half["ci_low"] == pytest.approx(0.236593, abs=1e-6)
    assert half["ci_high"] == pytest.approx(0.763407, abs=1e-6)
    full = wilson_confidence_interval(10, 10)
    assert full["rate"] == 1.0
    assert full["ci_low"] == pytest.approx(0.722467, abs=1e-6)
    assert full["ci_high"] == pytest.approx(1.0, abs=1e-12)
    assert full["ci_high"] <= 1.0
    assert (full["successes"], full["total"]) == (10, 10)
    # El intervalo es simétrico alrededor de 0.5 e incluye siempre la tasa observada.
    assert half["ci_low"] + half["ci_high"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("successes", "total"), [(11, 10), (-1, 10), (0, -1), (-1, -1)])
def test_wilson_confidence_interval_rejects_invalid_inputs(successes: int, total: int) -> None:
    from ciryn.evaluation import wilson_confidence_interval

    with pytest.raises(ValueError):
        wilson_confidence_interval(successes, total)


def _write_blind_suite(tmp_path: Path, n_items: int = 3) -> Path:
    import yaml

    suite = {
        "suite": "CIRYN-Eval-Blind-v1-test",
        "items": [
            {
                "id": f"b{i:02d}",
                "category": "basic_world_facts",
                "language": "es",
                "question": f"Pregunta sintética número {i} sobre un hecho inventado",
                "expected_answers": [f"respuesta {i}"],
            }
            for i in range(n_items)
        ],
    }
    path = tmp_path / "private" / "blind_suite.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(suite, allow_unicode=True), encoding="utf-8")
    return path


def _write_seal(tmp_path: Path, payload: dict[str, object]) -> Path:
    import yaml

    path = tmp_path / "blind_eval_seal.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_load_sealed_blind_suite_accepts_valid_seal(tmp_path: Path) -> None:
    import hashlib

    from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite

    suite_path = _write_blind_suite(tmp_path)
    digest = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    assert compute_file_sha256(suite_path) == digest
    seal = _write_seal(
        tmp_path, {"suite": "CIRYN-Eval-Blind-v1", "sha256": digest, "item_count": 3}
    )

    loaded = load_sealed_blind_suite(suite_path, seal_metadata_path=seal)
    assert len(loaded["items"]) == 3
    assert loaded["seal_verification"] == {"sha256": digest, "item_count": 3, "verified": True}


def test_load_sealed_blind_suite_rejects_one_byte_change(tmp_path: Path) -> None:
    from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite

    suite_path = _write_blind_suite(tmp_path)
    seal = _write_seal(
        tmp_path, {"sha256": compute_file_sha256(suite_path), "item_count": 3}
    )
    data = bytearray(suite_path.read_bytes())
    idx = data.index(b"0 sobre")  # cambia "número 0" por "número 1": sigue siendo YAML válido
    data[idx] = ord("1")
    suite_path.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="SHA-256"):
        load_sealed_blind_suite(suite_path, seal_metadata_path=seal)


def test_load_sealed_blind_suite_rejects_item_count_mismatch(tmp_path: Path) -> None:
    from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite

    suite_path = _write_blind_suite(tmp_path)
    seal = _write_seal(
        tmp_path, {"sha256": compute_file_sha256(suite_path), "item_count": 4}
    )
    with pytest.raises(ValueError, match="preguntas"):
        load_sealed_blind_suite(suite_path, seal_metadata_path=seal)


@pytest.mark.parametrize("leak_key", ["prompts", "questions", "items"])
def test_load_sealed_blind_suite_rejects_plaintext_questions(
    tmp_path: Path, leak_key: str
) -> None:
    from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite

    suite_path = _write_blind_suite(tmp_path)
    seal = _write_seal(
        tmp_path,
        {
            "sha256": compute_file_sha256(suite_path),
            "item_count": 3,
            leak_key: [{"question": "Pregunta filtrada"}],
        },
    )
    with pytest.raises(ValueError, match="en claro"):
        load_sealed_blind_suite(suite_path, seal_metadata_path=seal)


def test_load_sealed_blind_suite_requires_seal_fields(tmp_path: Path) -> None:
    from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite

    suite_path = _write_blind_suite(tmp_path)
    no_sha = _write_seal(tmp_path, {"item_count": 3})
    with pytest.raises(ValueError, match="sha256"):
        load_sealed_blind_suite(suite_path, seal_metadata_path=no_sha)
    no_count = _write_seal(tmp_path, {"sha256": compute_file_sha256(suite_path)})
    with pytest.raises(ValueError, match="item_count"):
        load_sealed_blind_suite(suite_path, seal_metadata_path=no_count)


def test_extract_blind_eval_texts_includes_question_context_and_answers() -> None:
    from ciryn.evaluation import extract_blind_eval_texts

    suite = {
        "items": [
            {
                "id": "b01",
                "category": "extractive_with_context",
                "language": "es",
                "question": "¿Dónde nació la autora?",
                "context": "La autora nació en Valparaíso en 1910.",
                "expected_answers": ["Valparaíso"],
            },
            {
                "id": "b02",
                "turns": [{"role": "user", "content": "Hola"}, {"role": "user", "content": "¿Y?"}],
            },
        ]
    }
    texts = extract_blind_eval_texts(suite)
    assert len(texts) == 2
    assert "¿Dónde nació la autora?" in texts[0]
    assert "La autora nació en Valparaíso en 1910." in texts[0]
    assert "Valparaíso" in texts[0]
    assert "b01" not in texts[0]
    assert "extractive_with_context" not in texts[0]
    assert texts[1] == "Hola\n¿Y?"
    with pytest.raises(ValueError):
        extract_blind_eval_texts({"prompts": []})
