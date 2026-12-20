"""Detección rápida de idioma sobre ventana corta (300 chars, corrige INC-006)."""

from __future__ import annotations

import logging

from ciryn._optional import import_data_extra

logging.getLogger("fast_langdetect").setLevel(logging.ERROR)


def detect_document_language(text: str, *, snippet_chars: int = 300) -> tuple[str, float]:
    """Detecta código ISO-639-1 y confianza usando `fast-langdetect` en modo baja memoria."""
    snippet = " ".join(text[:snippet_chars].split())
    if not snippet:
        return "", 0.0
    fast_langdetect = import_data_extra("fast_langdetect", feature="La detección de idioma")
    result = fast_langdetect.detect(snippet, low_memory=True)
    if isinstance(result, list):
        item = result[0] if result else {}
    else:
        item = result
    lang = str(item.get("lang", "")).lower().strip()
    score = float(item.get("score", 0.0))
    return lang, score


def matches_language(
    text: str,
    expected_lang: str,
    *,
    snippet_chars: int = 300,
    threshold: float = 0.80,
) -> bool:
    """Devuelve True si el documento coincide con `expected_lang` por encima del umbral."""
    lang, score = detect_document_language(text, snippet_chars=snippet_chars)
    return lang == expected_lang.lower() and score >= threshold
