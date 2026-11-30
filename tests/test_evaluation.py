"""Pruebas unitarias matemáticas y de regresión del módulo de evaluación (Fase 07)."""

from __future__ import annotations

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
        "test_es.bin", "es", 3.8, 0.01, 0.02, 44.7, 43.8, 45.6,
        5.48, 1000, 2, 1000, 100.0, 1.0, 1000.0,
    )
    en = SplitPerplexityResult(
        "test_en.bin", "en", 4.0, 0.01, 0.02, 54.6, 53.5, 55.7,
        5.77, 1000, 2, 1000, 100.0, 1.0, 1000.0,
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
