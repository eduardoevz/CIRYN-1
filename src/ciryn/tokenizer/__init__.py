"""Módulo del tokenizador propio CIRYN-Tok-v1 (Byte-Level BPE, 16K, ES/EN)."""

from ciryn.tokenizer.metrics import (
    build_multilingual_roundtrip_suite,
    evaluate_tokenizer,
)
from ciryn.tokenizer.sample import (
    collect_bilingual_sample,
    iter_jsonl_texts,
    normalize_document,
)
from ciryn.tokenizer.trainer import (
    compute_file_sha256,
    save_tokenizer_artifacts,
    train_bpe_tokenizer,
    train_unigram_baseline,
)
from ciryn.tokenizer.wrapper import CIRYNTokenizer

__all__ = [
    "CIRYNTokenizer",
    "build_multilingual_roundtrip_suite",
    "collect_bilingual_sample",
    "compute_file_sha256",
    "evaluate_tokenizer",
    "iter_jsonl_texts",
    "normalize_document",
    "save_tokenizer_artifacts",
    "train_bpe_tokenizer",
    "train_unigram_baseline",
]
