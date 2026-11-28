"""Métricas cuantitativas ES/EN y suite de pruebas round-trip para evaluación de tokenizadores."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any

from tokenizers import Tokenizer


def build_multilingual_roundtrip_suite() -> list[str]:
    """Genera >200 cadenas representativas ES/EN (tildes, ñ, ¿¡, código, emojis, espacios, NFD)."""
    base_cases = [
        # Español con tildes, diéresis, ñ, signos invertidos y morfología rica
        "¡Hola, mundo! ¿Cómo estás hoy?",
        "La lingüística computacional en español requiere atención especial a la acentuación.",
        "Pingüino, cigüeña, vergüenza, antigüedad, bilingüe, desagüe.",
        "Árbol, Éxito, Ímpetu, Óptimo, Último, Ñandú, Ü.",
        "El niño comió paella española mientras escuchaba música clásica.",
        "¿Por qué razón el modelo autorregresivo predice el siguiente token?",
        "¡Atención! El cálculo numérico en FP32 evita inestabilidades en CPU.",
        "Conjugaciones: caminábamos, hubiéramos, construyésemos, desarrollándose, dígaselo.",
        "Precios y símbolos: €120,50 — $99.95 — 50% de descuento — Nº 42.",
        "«Comillas latinas», ‘simples’, “dobles”, guiones — largos y cortos -.",
        # Formas NFD descompuestas (deben normalizarse a NFC y hacer round-trip NFC exacto)
        unicodedata.normalize("NFD", "canción, pingüino, mañana, educación, país, árbol"),
        unicodedata.normalize("NFD", "Érase una vez un pequeño dragón en España."),
        # Inglés natural, contracciones y técnico
        "Hello world! How are you doing today?",
        "Don't assume CUDA availability; we're training CIRYN-1 from scratch on CPU.",
        "It's a decoder-only Transformer using RoPE, Pre-RMSNorm, SwiGLU, and Weight Tying.",
        "They've evaluated perplexity independently on Spanish and English held-out corpora.",
        "I'd rather build a small, verifiable model than an unverified giant.",
        # Code-switching ES / EN
        "El pipeline de training usa memory mapping con numpy.uint16 para ahorrar RAM.",
        "Please explain cómo funciona la atención causal (causal self-attention) paso a paso.",
        "CIRYN-1 responde en español e inglés manteniendo coherencia contextual.",
        # Números, fechas y formatos técnicos
        "2026-11-28T01:45:00Z | loss=2.3451 | ppl=10.43 | step=102400 | tokens=10621184",
        "IP: 127.0.0.1:8000 | v1.0.0-beta | SHA-256: 0123456789abcdef",
        # Código Python y JSON
        (
            "def rms_norm(x, eps=1e-6):\n"
            "    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()\n"
        ),
        '{"model": "CIRYN-1-Small", "vocab_size": 16384, "languages": ["es", "en"]}',
        # Espacios múltiples, tabulaciones y saltos de línea
        "Línea uno.\nLínea dos.\n\nPárrafo tres con   tres espacios y\tuna tabulación.",
        "   espacios al inicio y al final   ",
        "\n\n",
        # Emojis y caracteres Unicode de otros idiomas (prueba de 0 [UNK])
        "Progreso CIRYN-1: 🚀✅🧠📊🇪🇸🇺🇸",
        (
            "Multilingüe futuro: Português (ação, coração), "
            "Français (été, œuvre), Deutsch (über, Straße)."
        ),
        "Símbolos matemáticos: ∑(x_i²) ≤ √n, α + β = γ, ∞ ≠ 0, → ↔ ⇒.",
    ]

    # Expandir determinísticamente a >200 casos variados (combinaciones ES/EN, números y puntuación)
    expanded: list[str] = list(base_cases)
    es_verbs = [
        "aprendiendo",
        "entrenándose",
        "evaluándose",
        "construyéndolo",
        "investigación",
        "arquitectura",
        "tokenización",
        "optimización",
        "reproducibilidad",
        "conversación",
    ]
    en_terms = [
        "autoregressive",
        "tokenization",
        "generalization",
        "reproducibility",
        "checkpointing",
        "benchmarking",
        "multilingual",
        "quantization",
        "attention",
        "embedding",
    ]
    for idx in range(180):
        v = es_verbs[idx % len(es_verbs)]
        t = en_terms[(idx * 3) % len(en_terms)]
        if idx % 3 == 0:
            expanded.append(f"¿Caso #{idx + 1}: {v} con precisión {idx * 17 + 3} en español?")
        elif idx % 3 == 1:
            expanded.append(f"Case #{idx + 1}: testing {t} (ratio={idx / 100:.2f}) in English!")
        else:
            expanded.append(f"Mix #{idx + 1}: ¡{v} + {t}! Año {2000 + (idx % 30)} — ñ/á/é/í/ó/ú.")
    return expanded


def _eval_language_split(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    unk_token_id: int | None = None,
) -> dict[str, Any]:
    total_chars = 0
    total_bytes = 0
    total_words = 0
    total_tokens = 0
    unk_count = 0

    batch_size = 256
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        for text, enc in zip(batch, encodings, strict=True):
            ids = enc.ids
            total_chars += len(text)
            total_bytes += len(text.encode("utf-8"))
            total_words += len(text.split())
            total_tokens += len(ids)
            if unk_token_id is not None:
                unk_count += sum(1 for tid in ids if tid == unk_token_id)

    fertility = (total_tokens / total_words) if total_words > 0 else 0.0
    bytes_per_token = (total_bytes / total_tokens) if total_tokens > 0 else 0.0
    unk_rate = (unk_count / total_tokens) if total_tokens > 0 else 0.0

    return {
        "docs": len(texts),
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "fertility_tokens_per_word": round(fertility, 4),
        "compression_bytes_per_token": round(bytes_per_token, 4),
        "unk_count": unk_count,
        "unk_rate": round(unk_rate, 6),
    }


def evaluate_tokenizer(
    tokenizer: Tokenizer,
    eval_es_texts: Sequence[str],
    eval_en_texts: Sequence[str],
    special_tokens: Sequence[str],
    *,
    unk_token_id: int | None = None,
) -> dict[str, Any]:
    """Evalúa fertilidad ES/EN, compresión, 0 UNK, round-trip NFC y atomicidad de especiales."""
    es_metrics = _eval_language_split(tokenizer, eval_es_texts, unk_token_id=unk_token_id)
    en_metrics = _eval_language_split(tokenizer, eval_en_texts, unk_token_id=unk_token_id)

    en_fert = en_metrics["fertility_tokens_per_word"]
    es_fert = es_metrics["fertility_tokens_per_word"]
    fertility_ratio = round(es_fert / en_fert, 4) if en_fert else 0.0

    suite = build_multilingual_roundtrip_suite()
    rt_passed = 0
    rt_failures: list[dict[str, str]] = []
    rt_unk_count = 0

    for sample in suite:
        expected = unicodedata.normalize("NFC", sample)
        enc = tokenizer.encode(sample, add_special_tokens=False)
        if unk_token_id is not None:
            rt_unk_count += sum(1 for tid in enc.ids if tid == unk_token_id)
        decoded = tokenizer.decode(enc.ids, skip_special_tokens=False)
        if decoded == expected:
            rt_passed += 1
        elif len(rt_failures) < 10:
            rt_failures.append({"expected": expected[:120], "decoded": decoded[:120]})

    specials_atomic = True
    specials_errors: list[str] = []
    for expected_id, tok in enumerate(special_tokens):
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if enc.ids != [expected_id]:
            specials_atomic = False
            specials_errors.append(f"{tok}: esperado [{expected_id}], obtenido {enc.ids}")

    # Verificar tokens especiales embebidos en un turno ChatML real
    chat_probe = "<|im_start|><|user|>\n¿Hola mundo?<|im_end|>"
    chat_ids = tokenizer.encode(chat_probe, add_special_tokens=False).ids
    expected_prefix = [
        tokenizer.token_to_id("<|im_start|>"),
        tokenizer.token_to_id("<|user|>"),
    ]
    expected_suffix = tokenizer.token_to_id("<|im_end|>")
    chat_specials_ok = (
        len(chat_ids) >= 3
        and chat_ids[:2] == expected_prefix
        and chat_ids[-1] == expected_suffix
    )

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "es": es_metrics,
        "en": en_metrics,
        "fertility_ratio_es_en": fertility_ratio,
        "roundtrip_suite": {
            "total_cases": len(suite),
            "passed": rt_passed,
            "exact_match_pct": round(100.0 * rt_passed / len(suite), 2),
            "unk_count": rt_unk_count,
            "sample_failures": rt_failures,
        },
        "special_tokens_atomic": specials_atomic and chat_specials_ok,
        "special_tokens_errors": specials_errors,
    }
