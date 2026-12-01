"""Estrategias de decodificación deterministas y filtros anti-repetición para CIRYN-1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class GenerationParams:
    """Parámetros validados de generación autoregresiva."""

    max_new_tokens: int = 128
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    min_p: float = 0.0
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 4
    seed: int | None = None
    use_cache: bool = True

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.max_new_tokens > 384:
            raise ValueError(f"max_new_tokens fuera de rango [1, 384]: {self.max_new_tokens}")
        if self.temperature < 0.0 or self.temperature > 2.0:
            raise ValueError(f"temperature fuera de rango [0.0, 2.0]: {self.temperature}")
        if self.top_k < 0 or self.top_k > 1000:
            raise ValueError(f"top_k fuera de rango [0, 1000]: {self.top_k}")
        if self.top_p <= 0.0 or self.top_p > 1.0:
            raise ValueError(f"top_p fuera de rango (0.0, 1.0]: {self.top_p}")
        if self.min_p < 0.0 or self.min_p > 1.0:
            raise ValueError(f"min_p fuera de rango [0.0, 1.0]: {self.min_p}")
        if self.repetition_penalty < 1.0 or self.repetition_penalty > 2.0:
            raise ValueError(
                f"repetition_penalty fuera de rango [1.0, 2.0]: {self.repetition_penalty}"
            )
        if self.no_repeat_ngram_size < 0 or self.no_repeat_ngram_size > 8:
            raise ValueError(
                f"no_repeat_ngram_size fuera de rango [0, 8]: {self.no_repeat_ngram_size}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_repetition_penalty(
    logits: Tensor,
    seen_token_ids: Sequence[int],
    penalty: float,
) -> Tensor:
    """Aplica penalización de repetición estilo CTRL sobre un vector de logits `(V,)`."""
    if penalty == 1.0 or not seen_token_ids:
        return logits
    if penalty < 1.0:
        raise ValueError(f"repetition_penalty debe ser >= 1.0, se recibió: {penalty}")
    out = logits.clone()
    vocab_size = out.numel()
    for tid in set(seen_token_ids):
        if 0 <= tid < vocab_size:
            val = float(out[tid].item())
            out[tid] = val * penalty if val < 0.0 else val / penalty
    return out


def apply_no_repeat_ngram_filter(
    logits: Tensor,
    generated_ids: Sequence[int],
    ngram_size: int,
) -> Tensor:
    """Bloquea (`-inf`) tokens que completarían un n-grama ya emitido en `generated_ids`."""
    if ngram_size < 2 or len(generated_ids) < ngram_size - 1:
        return logits
    prefix_len = ngram_size - 1
    prefix = tuple(generated_ids[-prefix_len:])
    banned: set[int] = set()
    limit = len(generated_ids) - ngram_size + 1
    for i in range(limit):
        if tuple(generated_ids[i : i + prefix_len]) == prefix:
            banned.add(int(generated_ids[i + prefix_len]))
    if not banned:
        return logits

    out = logits.clone()
    vocab_size = out.numel()
    for tid in banned:
        if 0 <= tid < vocab_size:
            out[tid] = float("-inf")
    # Salvaguarda numérica: evitar vector 100% -inf (NaN en softmax)
    if bool(torch.isneginf(out).all().item()):
        return logits
    return out


def apply_min_p_filter(logits: Tensor, min_p: float) -> Tensor:
    """Poda tokens con probabilidad `< min_p * max(prob)`, preservando siempre el `argmax`."""
    if min_p < 0.0 or min_p > 1.0:
        raise ValueError(f"min_p fuera de rango [0.0, 1.0]: {min_p}")
    if min_p == 0.0:
        return logits
    if logits.ndim != 1:
        raise ValueError(f"logits debe ser 1D (V,), se recibió: {tuple(logits.shape)}")

    probs = F.softmax(logits, dim=-1)
    top_prob = probs.max()
    threshold = top_prob * float(min_p)
    remove_mask = probs < threshold
    # Garantizar siempre al menos 1 token candidato (evita vector 100% -inf / NaN)
    top_idx = int(torch.argmax(logits).item())
    remove_mask[top_idx] = False
    return torch.where(remove_mask, torch.full_like(logits, float("-inf")), logits)


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    generator: torch.Generator | None = None,
) -> int:
    """Selecciona el siguiente token en modo greedy (`T=0`) o muestreo min-p / top-k / nucleus."""
    if logits.ndim != 1:
        raise ValueError(f"logits debe ser 1D (V,), se recibió: {tuple(logits.shape)}")
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits / float(temperature)

    if min_p > 0.0:
        scaled = apply_min_p_filter(scaled, min_p)

    if top_k > 0 and top_k < scaled.numel():
        top_vals, _ = torch.topk(scaled, top_k)
        cutoff = top_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        # Conservar siempre el token más probable (desplazar máscara 1 posición a la derecha)
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        filtered = torch.where(
            remove_mask,
            torch.full_like(sorted_logits, float("-inf")),
            sorted_logits,
        )
        restored = torch.full_like(scaled, float("-inf"))
        restored.scatter_(0, sorted_indices, filtered)
        scaled = restored

    probs = F.softmax(scaled, dim=-1)
    idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(idx.item())
