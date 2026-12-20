"""Detección y enmascaramiento auditable de PII con validación, contexto y política por fuente.

Implementa el acuerdo #10 B+C de la Fase 18 para emails, IPv4, tarjetas y teléfonos.

Políticas (`PiiPolicy`):

| Detección | `strict` (por defecto) | `web` | `curated` |
|---|---|---|---|
| Email | todos | todos | excepto dominios `example.com/org/net` |
| IPv4 | todas | excepto versiones y reservadas | excepto versiones y reservadas |
| Tarjeta | Luhn | Luhn + IIN | además, sin formato de tarjeta exige contexto de pago |
| Teléfono | todos | excepto ISBN | excepto ISBN; exige prefijo `+` o contexto telefónico |

`strict` reproduce la detección con la que se construyeron `dataset_v1` y `anneal_v1`, incluido
que se come el separador que sigue a una tarjeta. Solo se diferencia en dos fugas corregidas, en las
que la caducidad (`MM/YY` o `MM/YYYY`) o el CVV ya no se toman como parte del número.

Las IP reservadas que se conservan son loopback (`127.0.0.0/8`), `0.0.0.0` y los rangos de
documentación de la RFC 5737. Las IP privadas (p. ej. `192.168.0.0/16`) se enmascaran.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Literal

PiiPolicy = Literal["strict", "web", "curated"]

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_EXAMPLE_DOMAIN_RE = re.compile(r"@(?:[a-z0-9-]+\.)*example\.(?:com|org|net)$", re.IGNORECASE)

_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
_RESERVED_NETWORKS = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "127.0.0.0/8",
        "0.0.0.0/32",
        "192.0.2.0/24",
        "198.51.100.0/24",
        "203.0.113.0/24",
    )
)
_VERSION_PREFIX_RE = re.compile(
    r"\b(?:v|ver\.?|version|versión|release)\s*[:=]?\s*$", re.IGNORECASE
)

# Candidatos a tarjetas de pago (13-19 dígitos agrupados con espacios o guiones)
_STRICT_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# Agrupación habitual impresa: 4-4-4-4(-3) o 4-6-5 (Amex), con un único tipo de separador
_CARD_LAYOUT_RE = re.compile(r"\d{4}([ -])(?:\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?|\d{6}\1\d{5})")
# Mes de caducidad absorbido al final del candidato y año que queda tras él
_EXPIRY_MONTH_RE = re.compile(r"[ -](?:0?[1-9]|1[0-2])[ -]?$")
_EXPIRY_YEAR_RE = re.compile(r" ?/ ?(?:\d{4}|\d{2})(?!\d)")
# CVV (u otro grupo corto) absorbido al final del candidato
_CVV_RE = re.compile(r" \d{3,4} ?$")
_CARD_CONTEXT_RE = re.compile(
    r"\b(?:tarjetas?|cards?|visa|mastercard|amex|american express|d[eé]bito|debit|"
    r"cvv|cvc|pagos?|payments?)\b",
    re.IGNORECASE,
)

# Teléfonos internacionales o formateados (>=10 dígitos; evita confundir rangos de años 1810-1821)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?(?:\d[\s.-]?){7,12}\d"
    r"|\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\d{3}[-.\s]\d{3}[-.\s]\d{4}"
    r")(?!\w)"
)
_ISBN_LABEL_RE = re.compile(r"\bISBN(?:[- ]?1[03])?\s*[:#]?\s*$", re.IGNORECASE)
_PHONE_CONTEXT_RE = re.compile(
    r"\b(?:tel|tlf|tel[eé]fonos?|phone|telephone|llamar|llama|llame|ll[aá]manos|call|"
    r"contacto|contact|whatsapp|m[oó]vil|celular|mobile|fax)\b",
    re.IGNORECASE,
)

# Caracteres a cada lado de la coincidencia en los que se busca contexto
_CONTEXT_BEFORE = 40
_CONTEXT_AFTER = 20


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


def _has_card_iin(digits: str) -> bool:
    """Comprueba que prefijo y longitud correspondan a Visa, Mastercard, Amex o Discover."""
    length = len(digits)
    if digits.startswith("4"):
        return length in (13, 16, 19)
    if digits.startswith(("34", "37")):
        return length == 15
    if 51 <= int(digits[:2]) <= 55 or 2221 <= int(digits[:4]) <= 2720:
        return length == 16
    is_discover = (
        digits.startswith(("6011", "65"))
        or 644 <= int(digits[:3]) <= 649
        or 622126 <= int(digits[:6]) <= 622925
    )
    return is_discover and 16 <= length <= 19


def _has_context(match: re.Match[str], pattern: re.Pattern[str]) -> bool:
    """Busca una señal de contexto alrededor de la coincidencia."""
    text = match.string
    before = text[max(0, match.start() - _CONTEXT_BEFORE) : match.start()]
    after = text[match.end() : match.end() + _CONTEXT_AFTER]
    return bool(pattern.search(before) or pattern.search(after))


def _is_version_or_reserved_ip(match: re.Match[str]) -> bool:
    text = match.string
    before = text[max(0, match.start() - _CONTEXT_BEFORE) : match.start()]
    if _VERSION_PREFIX_RE.search(before):
        return True
    # Fragmento de una numeración más larga (p. ej. 1.2.3.4.5)
    if re.search(r"\d\.$", before) or re.match(r"\.\d", text[match.end() :]):
        return True
    address = ipaddress.ip_address(match.group(0))
    return any(address in network for network in _RESERVED_NETWORKS)


def _is_isbn(match: re.Match[str]) -> bool:
    """Reconoce un ISBN por su etiqueta o por el prefijo 978/979 seguido de más grupos."""
    raw = match.group(0)
    if raw.startswith("+"):
        return False
    text = match.string
    if _ISBN_LABEL_RE.search(text[max(0, match.start() - _CONTEXT_BEFORE) : match.start()]):
        return True
    return raw.startswith(("978", "979")) and bool(re.match(r"-\d", text[match.end() :]))


def mask_pii(text: str, *, policy: PiiPolicy = "strict") -> tuple[str, dict[str, int]]:
    """Reemplaza PII detectada por marcadores explícitos y devuelve conteos por categoría.

    `policy` ajusta qué coincidencias se consideran PII (ver la tabla del módulo). Los conteos
    solo incluyen lo que se ha enmascarado.
    """
    counts = {"email": 0, "ip": 0, "card": 0, "phone": 0}

    def _replace_email(match: re.Match[str]) -> str:
        raw = match.group(0)
        if policy == "curated" and _EXAMPLE_DOMAIN_RE.search(raw):
            return raw
        counts["email"] += 1
        return "<EMAIL>"

    text = _EMAIL_RE.sub(_replace_email, text)

    def _replace_ip(match: re.Match[str]) -> str:
        if policy != "strict" and _is_version_or_reserved_ip(match):
            return match.group(0)
        counts["ip"] += 1
        return "<IP>"

    text = _IPV4_RE.sub(_replace_ip, text)

    def _is_card(number: str, match: re.Match[str]) -> bool:
        digits = "".join(ch for ch in number if ch.isdigit())
        if not luhn_check(digits):
            return False
        if policy == "strict":
            return True
        if not _has_card_iin(digits):
            return False
        return (
            policy != "curated"
            or bool(_CARD_LAYOUT_RE.fullmatch(number))
            or _has_context(match, _CARD_CONTEXT_RE)
        )

    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        month = _EXPIRY_MONTH_RE.search(raw)
        if month and _EXPIRY_YEAR_RE.match(match.string, match.end()):
            number = raw[: month.start()]
            if _is_card(number, match):
                counts["card"] += 1
                return "<CARD>" + raw[month.start() :]
        if _is_card(raw, match):
            counts["card"] += 1
            return "<CARD>"
        cvv = _CVV_RE.search(raw)
        if cvv:
            number = raw[: cvv.start()]
            digits = "".join(ch for ch in number if ch.isdigit())
            # Se exige IIN también en `strict` para no enmascarar series numéricas cualesquiera
            if (
                (number.isdigit() or _CARD_LAYOUT_RE.fullmatch(number))
                and _has_card_iin(digits)
                and _is_card(number, match)
            ):
                counts["card"] += 1
                return "<CARD>" + raw[cvv.start() :]
        return raw

    candidate_re = _STRICT_CARD_CANDIDATE_RE if policy == "strict" else _CARD_CANDIDATE_RE
    text = candidate_re.sub(_replace_card, text)

    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if not 10 <= len(digits) <= 15:
            return raw
        if policy != "strict" and _is_isbn(match):
            return raw
        if (
            policy == "curated"
            and not raw.startswith("+")
            and not _has_context(match, _PHONE_CONTEXT_RE)
        ):
            return raw
        counts["phone"] += 1
        return "<PHONE>"

    text = _PHONE_RE.sub(_replace_phone, text)
    return text, counts


def filter_and_mask_pii(
    text: str,
    *,
    max_matches: int = 5,
    policy: PiiPolicy = "strict",
) -> tuple[str | None, dict[str, int]]:
    """Enmascara PII y descarta el documento si excede `max_matches` coincidencias totales."""
    masked, counts = mask_pii(text, policy=policy)
    if sum(counts.values()) > max_matches:
        return None, counts
    return masked, counts
