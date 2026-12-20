"""Paquete público de evaluación lingüística, multilingüe y técnica (Fases 07 y 18)."""

from ciryn.evaluation.blind_eval import (
    answer_matches_strict,
    compute_file_sha256,
    evaluate_blind_suite_results,
    extract_blind_eval_texts,
    load_sealed_blind_suite,
    wilson_confidence_interval,
    write_human_rubric_csv,
)
from ciryn.evaluation.chat_eval import evaluate_chat_suite, load_chat_eval_suite
from ciryn.evaluation.factual_eval import (
    answer_matches_expected,
    detect_false_refusals,
    evaluate_factual_suite,
    is_abstention_response,
    load_factual_eval_suite,
    normalize_eval_text,
)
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
    "answer_matches_expected",
    "answer_matches_strict",
    "apply_repetition_penalty",
    "compute_bilingual_gap",
    "compute_distinct_n",
    "compute_file_sha256",
    "compute_logits_cross_entropy",
    "compute_ngram_repetition",
    "compute_perplexity_from_loss",
    "detect_false_refusals",
    "evaluate_blind_suite_results",
    "evaluate_chat_suite",
    "evaluate_factual_suite",
    "evaluate_memmap_perplexity",
    "evaluate_prompt_suite",
    "extract_blind_eval_texts",
    "generate_text",
    "is_abstention_response",
    "load_chat_eval_suite",
    "load_factual_eval_suite",
    "load_sealed_blind_suite",
    "normalize_eval_text",
    "run_technical_benchmarks",
    "sample_next_token",
    "wilson_confidence_interval",
    "write_human_rubric_csv",
]
