"""Limpieza determinista NFC, fragmentación de textos largos y filtros anti-OCR (Fase 03)."""

from __future__ import annotations

import html
import re
import unicodedata

from ciryn.config.schema import DataQualityConfig

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]{0,30}(?:\s+[^<>]{0,120})?/?>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_ALLOWED_PUNCT = frozenset(".,;:!?¿¡\"'()[]{}-–—/\\@#$%&*+=<>«»‘’“”°ºª€£¥")


def clean_text(raw_text: str) -> str:
    """Normaliza a Unicode NFC y elimina caracteres de control y HTML residual."""
    text = (
        raw_text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
        .replace("\x85", "\n")
    )
    text = _CONTROL_RE.sub("", text)
    if "<" in text and ">" in text:
        text = _SCRIPT_STYLE_RE.sub(" ", text)
        text = _HTML_TAG_RE.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _split_long_text(text: str, *, max_chunk_chars: int, max_chunks: int) -> list[str]:
    """Divide textos largos (ej. libros) en segmentos coherentes por párrafo/espacio."""
    if len(text) <= max_chunk_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total and len(chunks) < max_chunks:
        end = min(start + max_chunk_chars, total)
        if end < total:
            para_cut = text.rfind("\n\n", start + max_chunk_chars // 2, end)
            if para_cut != -1:
                end = para_cut
            else:
                space_cut = text.rfind(" ", start + max_chunk_chars // 2, end)
                if space_cut != -1:
                    end = space_cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
        while start < total and text[start] in (" ", "\n", "\t"):
            start += 1
    return chunks


def check_quality(text: str, cfg: DataQualityConfig) -> tuple[bool, str | None]:
    """Aplica filtros heurísticos de calidad y anti-OCR en tiempo lineal O(N)."""
    if len(text) < cfg.min_chars:
        return False, "too_short"

    # Control de líneas repetitivas internas (boilerplate/navegación)
    nontrivial_lines = [ln for ln in text.split("\n") if len(ln) >= 20]
    if len(nontrivial_lines) >= 4:
        unique_lines = len(set(nontrivial_lines))
        dup_ratio = 1.0 - (unique_lines / len(nontrivial_lines))
        if dup_ratio > cfg.max_dup_line_ratio:
            return False, "dup_lines"

    non_ws = 0
    alpha = 0
    symbols = 0
    for ch in text:
        if ch.isspace():
            continue
        non_ws += 1
        if ch.isalpha():
            alpha += 1
        elif not ch.isdigit() and ch not in _ALLOWED_PUNCT:
            symbols += 1

    if non_ws == 0:
        return False, "empty"

    if (alpha / non_ws) < cfg.min_alpha_ratio:
        return False, "low_alpha"

    if (symbols / non_ws) > cfg.max_symbol_ratio:
        return False, "high_symbol"

    # Heurística anti-OCR: texto escaneado roto suele exceder 5% de barras inclinadas
    if (text.count("/") / non_ws) > 0.05:
        return False, "ocr_slash_noise"

    words = text.split()
    if len(words) < 20:
        return False, "too_few_words"

    mean_word_len = sum(len(w) for w in words) / len(words)
    if mean_word_len < cfg.min_mean_word_len or mean_word_len > cfg.max_mean_word_len:
        return False, "bad_word_len"

    return True, None


def clean_and_split_document(
    raw_text: str,
    cfg: DataQualityConfig,
) -> tuple[list[str], str | None]:
    """Limpia, segmenta y filtra un documento devolviendo sus fragmentos válidos."""
    cleaned = clean_text(raw_text)
    if len(cleaned) < cfg.min_chars:
        return [], "too_short"

    chunks = _split_long_text(
        cleaned,
        max_chunk_chars=cfg.max_chunk_chars,
        max_chunks=cfg.max_chunks_per_doc,
    )
    valid: list[str] = []
    first_reason: str | None = None
    for chunk in chunks:
        ok, reason = check_quality(chunk, cfg)
        if ok:
            valid.append(chunk)
        elif first_reason is None:
            first_reason = reason
    return valid, (None if valid else first_reason)
