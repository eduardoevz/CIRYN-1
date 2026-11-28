"""Detección y enmascaramiento auditable de PII (emails, teléfonos, IPs y tarjetas Luhn)."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
# Candidatos a tarjetas de pago (13-19 dígitos agrupados con espacios o guiones)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
# Teléfonos internacionales o formateados (>=10 dígitos; evita confundir rangos de años 1810-1821)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?(?:\d[\s.-]?){7,12}\d"
    r"|\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\d{3}[-.\s]\d{3}[-.\s]\d{4}"
    r")(?!\w)"
)


def luhn_check(digits: str) -> bool:
    """Valida una secuencia de dígitos mediante el algoritmo de Luhn."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Reemplaza PII detectada por marcadores explícitos y devuelve conteos por categoría."""
    counts = {"email": 0, "ip": 0, "card": 0, "phone": 0}

    text, n_email = _EMAIL_RE.subn("<EMAIL>", text)
    counts["email"] = n_email

    text, n_ip = _IPV4_RE.subn("<IP>", text)
    counts["ip"] = n_ip

    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if luhn_check(digits):
            counts["card"] += 1
            return "<CARD>"
        return raw

    text = _CARD_CANDIDATE_RE.sub(_replace_card, text)

    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 10 <= len(digits) <= 15:
            counts["phone"] += 1
            return "<PHONE>"
        return raw

    text = _PHONE_RE.sub(_replace_phone, text)
    return text, counts


def filter_and_mask_pii(
    text: str,
    *,
    max_matches: int = 5,
) -> tuple[str | None, dict[str, int]]:
    """Enmascara PII y descarta el documento si excede `max_matches` coincidencias totales."""
    masked, counts = mask_pii(text)
    if sum(counts.values()) > max_matches:
        return None, counts
    return masked, counts
