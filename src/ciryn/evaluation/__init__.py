"""Paquete público de evaluación lingüística, multilingüe y técnica (Fase 07)."""

from ciryn.evaluation.chat_eval import evaluate_chat_suite, load_chat_eval_suite
from ciryn.evaluation.generation_metrics import (
    GenerationSample,
    apply_repetition_penalty,
    compute_distinct_n,
    compute_ngram_repetition,
    evaluate_prompt_suite,
    generate_text,
    sample_next_token,
)
from ciryn.evaluation.perplexity import (
    SplitPerplexityResult,
    compute_bilingual_gap,
    compute_logits_cross_entropy,
    compute_perplexity_from_loss,
    evaluate_memmap_perplexity,
)
from ciryn.evaluation.tech_bench import run_technical_benchmarks

__all__ = [
    "GenerationSample",
    "SplitPerplexityResult",
    "apply_repetition_penalty",
    "compute_bilingual_gap",
    "compute_distinct_n",
    "compute_logits_cross_entropy",
    "compute_ngram_repetition",
    "compute_perplexity_from_loss",
    "evaluate_chat_suite",
    "evaluate_memmap_perplexity",
    "evaluate_prompt_suite",
    "generate_text",
    "load_chat_eval_suite",
    "run_technical_benchmarks",
    "sample_next_token",
]
