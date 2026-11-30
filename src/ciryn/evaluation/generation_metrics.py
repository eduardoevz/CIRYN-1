"""Generación determinista (greedy y muestreo) y métricas de degeneración/diversidad."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ciryn.data.language import detect_document_language
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer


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


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Selecciona el siguiente token en modo greedy (`T=0`) o muestreo top-k / nucleus."""
    if logits.ndim != 1:
        raise ValueError(f"logits debe ser 1D (V,), se recibió: {tuple(logits.shape)}")
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits / float(temperature)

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


def compute_ngram_repetition(token_ids: Sequence[int], n: int) -> float:
    """Calcula la tasa de repetición `rep-n = 1 - unique(n-grams) / total(n-grams)`."""
    if n < 1:
        raise ValueError(f"n debe ser >= 1, se recibió: {n}")
    if len(token_ids) < n:
        return 0.0
    total = len(token_ids) - n + 1
    unique = len({tuple(token_ids[i : i + n]) for i in range(total)})
    return 1.0 - (float(unique) / float(total))


def compute_distinct_n(token_ids: Sequence[int], n: int) -> float:
    """Calcula diversidad léxica `distinct-n = unique(n-grams) / total(n-grams)`."""
    if n < 1:
        raise ValueError(f"n debe ser >= 1, se recibió: {n}")
    if len(token_ids) < n:
        return 0.0
    total = len(token_ids) - n + 1
    unique = len({tuple(token_ids[i : i + n]) for i in range(total)})
    return float(unique) / float(total)


@dataclass(frozen=True)
class GenerationSample:
    """Resultado individual de generación con métricas de degeneración y velocidad."""

    prompt: str
    expected_lang: str
    regime: str
    continuation: str
    prompt_tokens: int
    generated_tokens: int
    stopped_by_eos: bool
    detected_lang: str
    detected_lang_score: float
    language_matches: bool
    rep_2: float
    rep_3: float
    rep_4: float
    distinct_1: float
    distinct_2: float
    elapsed_seconds: float
    tokens_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def generate_text(
    model: CIRYNTransformer,
    tokenizer: CIRYNTokenizer,
    prompt: str,
    *,
    expected_lang: str = "",
    regime: str = "greedy",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int = 42,
    use_cache: bool = True,
) -> tuple[GenerationSample, list[int]]:
    """Genera texto autoregresivamente en `eval()` con KV-cache y generador local determinista."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    max_ctx = model.config.max_seq_len
    if len(prompt_ids) >= max_ctx:
        prompt_ids = prompt_ids[-(max_ctx - 1) :]
    steps = min(max_new_tokens, max(0, max_ctx - len(prompt_ids)))

    stop_ids = {tokenizer.eos_id, tokenizer.im_end_id}
    generated: list[int] = []
    stopped_by_eos = False
    t0 = time.perf_counter()

    try:
        if steps > 0:
            context_ids = list(prompt_ids)
            if use_cache:
                inp = torch.tensor([prompt_ids], dtype=torch.long)
                out = model(inp, use_cache=True)
                past_kv = out.past_key_values
                next_logits = apply_repetition_penalty(
                    out.logits[0, -1], context_ids, repetition_penalty
                )
                next_id = sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=gen,
                )
                generated.append(next_id)
                context_ids.append(next_id)

                for _ in range(steps - 1):
                    if next_id in stop_ids:
                        stopped_by_eos = True
                        break
                    step_inp = torch.tensor([[next_id]], dtype=torch.long)
                    out = model(step_inp, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    next_logits = apply_repetition_penalty(
                        out.logits[0, -1], context_ids, repetition_penalty
                    )
                    next_id = sample_next_token(
                        next_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        generator=gen,
                    )
                    generated.append(next_id)
                    context_ids.append(next_id)
                if generated and generated[-1] in stop_ids:
                    stopped_by_eos = True
            else:
                for _ in range(steps):
                    inp = torch.tensor([context_ids], dtype=torch.long)
                    out = model(inp, use_cache=False)
                    next_logits = apply_repetition_penalty(
                        out.logits[0, -1], context_ids, repetition_penalty
                    )
                    next_id = sample_next_token(
                        next_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        generator=gen,
                    )
                    generated.append(next_id)
                    context_ids.append(next_id)
                    if next_id in stop_ids:
                        stopped_by_eos = True
                        break
    finally:
        if was_training:
            model.train()

    elapsed = time.perf_counter() - t0
    continuation = tokenizer.decode(generated, skip_special_tokens=False)
    det_lang, det_score = detect_document_language(continuation)
    lang_ok = bool(expected_lang) and det_lang == expected_lang.lower()

    sample = GenerationSample(
        prompt=prompt,
        expected_lang=expected_lang,
        regime=regime,
        continuation=continuation,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        stopped_by_eos=stopped_by_eos,
        detected_lang=det_lang,
        detected_lang_score=round(det_score, 4),
        language_matches=lang_ok,
        rep_2=round(compute_ngram_repetition(generated, 2), 4),
        rep_3=round(compute_ngram_repetition(generated, 3), 4),
        rep_4=round(compute_ngram_repetition(generated, 4), 4),
        distinct_1=round(compute_distinct_n(generated, 1), 4),
        distinct_2=round(compute_distinct_n(generated, 2), 4),
        elapsed_seconds=round(elapsed, 4),
        tokens_per_sec=round(float(len(generated)) / max(elapsed, 1e-9), 2),
    )
    return sample, generated


def _aggregate_samples(samples: Sequence[GenerationSample]) -> dict[str, float | int]:
    if not samples:
        return {}
    n = float(len(samples))
    return {
        "count": len(samples),
        "mean_generated_tokens": round(sum(s.generated_tokens for s in samples) / n, 2),
        "mean_rep_2": round(sum(s.rep_2 for s in samples) / n, 4),
        "mean_rep_3": round(sum(s.rep_3 for s in samples) / n, 4),
        "mean_rep_4": round(sum(s.rep_4 for s in samples) / n, 4),
        "mean_distinct_1": round(sum(s.distinct_1 for s in samples) / n, 4),
        "mean_distinct_2": round(sum(s.distinct_2 for s in samples) / n, 4),
        "language_match_rate": round(sum(1 for s in samples if s.language_matches) / n, 4),
        "mean_tokens_per_sec": round(sum(s.tokens_per_sec for s in samples) / n, 2),
    }


def evaluate_prompt_suite(
    model: CIRYNTransformer,
    tokenizer: CIRYNTokenizer,
    *,
    prompts_es: Sequence[str],
    prompts_en: Sequence[str],
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Evalúa todos los prompts ES/EN en Greedy y Muestreo Controlado sin filtrar muestras."""
    regimes: dict[str, dict[str, Any]] = {}
    prompt_pairs = [(p, "es") for p in prompts_es] + [(p, "en") for p in prompts_en]

    configs = [
        ("greedy", 0.0, 0, 1.0, 1.0),
        ("controlled_sampling", temperature, top_k, top_p, repetition_penalty),
    ]

    for regime_name, temp, tk, tp, rp in configs:
        all_samples: list[GenerationSample] = []
        for idx, (prompt, lang) in enumerate(prompt_pairs):
            sample, _ = generate_text(
                model,
                tokenizer,
                prompt,
                expected_lang=lang,
                regime=regime_name,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_k=tk,
                top_p=tp,
                repetition_penalty=rp,
                seed=seed + idx,
                use_cache=True,
            )
            all_samples.append(sample)

        es_samples = [s for s in all_samples if s.expected_lang == "es"]
        en_samples = [s for s in all_samples if s.expected_lang == "en"]
        regimes[regime_name] = {
            "decoding_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": temp,
                "top_k": tk,
                "top_p": tp,
                "repetition_penalty": rp,
                "base_seed": seed,
            },
            "aggregates": {
                "overall": _aggregate_samples(all_samples),
                "es": _aggregate_samples(es_samples),
                "en": _aggregate_samples(en_samples),
            },
            "samples": [s.to_dict() for s in all_samples],
        }
    return regimes
