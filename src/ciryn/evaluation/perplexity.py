"""Evaluación matemática y determinista de Cross-Entropy y Perplejidad (Fase 07)."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ciryn.model.transformer import CIRYNTransformer
from ciryn.training.dataset import MemmapDataset


def compute_logits_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
) -> float:
    """Calcula la pérdida cross-entropy media exacta sobre logits `(B, T, V)` y `targets`."""
    if logits.ndim != 3:
        raise ValueError(f"logits debe tener forma (B, T, V), se recibió: {tuple(logits.shape)}")
    if targets.shape != logits.shape[:2]:
        raise ValueError(
            f"targets {tuple(targets.shape)} no coincide con logits[:2] {tuple(logits.shape[:2])}."
        )
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    return float(loss.item())


def compute_perplexity_from_loss(loss: float, *, max_exp: float = 20.0) -> float:
    """Convierte cross-entropy en nats a perplejidad `exp(loss)` con tope anti-overflow."""
    if not math.isfinite(loss):
        raise ValueError(f"La pérdida debe ser finita, se recibió: {loss}")
    return math.exp(min(loss, max_exp))


@dataclass(frozen=True)
class SplitPerplexityResult:
    """Resultados auditables de evaluación lingüística sobre un split `test_*` o `val_*`."""

    split_name: str
    language: str
    loss: float
    se_loss: float
    ci95_loss: float
    ppl: float
    ppl_ci95_low: float
    ppl_ci95_high: float
    bits_per_token: float
    tokens_evaluated: int
    blocks_evaluated: int
    total_split_tokens: int
    coverage_pct: float
    eval_seconds: float
    tokens_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def evaluate_memmap_perplexity(
    model: CIRYNTransformer,
    dataset: MemmapDataset,
    *,
    split_name: str,
    language: str,
    batch_size: int = 2,
    max_blocks: int | None = 512,
) -> SplitPerplexityResult:
    """Evalúa Cross-Entropy y PPL sobre bloques no solapados en modo `eval()` sin gradientes."""
    if batch_size < 1:
        raise ValueError(f"batch_size debe ser >= 1, se recibió: {batch_size}")

    non_overlap_blocks = (dataset.num_tokens - 1) // dataset.seq_len
    if non_overlap_blocks < 1:
        raise ValueError(
            f"El split {split_name} tiene muy pocos tokens ({dataset.num_tokens}) "
            f"para seq_len={dataset.seq_len}."
        )

    block_indices: np.ndarray[Any, np.dtype[np.int64]]
    if max_blocks is None or max_blocks >= non_overlap_blocks:
        block_indices = np.arange(non_overlap_blocks, dtype=np.int64)
    else:
        if max_blocks < 1:
            raise ValueError(f"max_blocks debe ser >= 1 o None, se recibió: {max_blocks}")
        block_indices = np.linspace(0, non_overlap_blocks - 1, num=max_blocks, dtype=np.int64)

    starts = block_indices * dataset.seq_len
    total_blocks = int(starts.shape[0])

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    block_losses: list[float] = []
    t0 = time.perf_counter()

    try:
        for offset in range(0, total_blocks, batch_size):
            batch_starts = starts[offset : offset + batch_size]
            x, y = dataset.get_batch_at_starts(batch_starts)
            x, y = x.to(device), y.to(device)
            out = model(x)
            # Pérdida por bloque (secuencia) para obtener media exacta y error estándar
            bsz, seq_len, vocab = out.logits.shape
            per_tok = F.cross_entropy(
                out.logits.reshape(-1, vocab),
                y.reshape(-1),
                reduction="none",
            ).reshape(bsz, seq_len)
            seq_means = per_tok.mean(dim=1)
            for val in seq_means.tolist():
                block_losses.append(float(val))
    finally:
        if was_training:
            model.train()

    elapsed = time.perf_counter() - t0
    arr = np.asarray(block_losses, dtype=np.float64)
    mean_loss = float(arr.mean())
    se_loss = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    ci95 = 1.96 * se_loss
    ppl = compute_perplexity_from_loss(mean_loss)
    ppl_low = compute_perplexity_from_loss(max(0.0, mean_loss - ci95))
    ppl_high = compute_perplexity_from_loss(mean_loss + ci95)
    tokens_eval = total_blocks * dataset.seq_len
    coverage = (float(tokens_eval) / float(dataset.num_tokens)) * 100.0

    return SplitPerplexityResult(
        split_name=split_name,
        language=language,
        loss=round(mean_loss, 6),
        se_loss=round(se_loss, 6),
        ci95_loss=round(ci95, 6),
        ppl=round(ppl, 4),
        ppl_ci95_low=round(ppl_low, 4),
        ppl_ci95_high=round(ppl_high, 4),
        bits_per_token=round(mean_loss / math.log(2.0), 6),
        tokens_evaluated=tokens_eval,
        blocks_evaluated=total_blocks,
        total_split_tokens=dataset.num_tokens,
        coverage_pct=round(coverage, 2),
        eval_seconds=round(elapsed, 3),
        tokens_per_sec=round(float(tokens_eval) / max(elapsed, 1e-9), 2),
    )


def compute_bilingual_gap(
    es: SplitPerplexityResult,
    en: SplitPerplexityResult,
) -> dict[str, float]:
    """Calcula la brecha multilingüe entre `test_es` y `test_en`."""
    mean_loss = 0.5 * (es.loss + en.loss)
    mean_ppl = compute_perplexity_from_loss(mean_loss)
    return {
        "mean_loss": round(mean_loss, 6),
        "mean_ppl": round(mean_ppl, 4),
        "delta_loss_es_minus_en": round(es.loss - en.loss, 6),
        "delta_ppl_es_minus_en": round(es.ppl - en.ppl, 4),
        "ppl_ratio_es_over_en": round(es.ppl / max(en.ppl, 1e-9), 4),
    }
