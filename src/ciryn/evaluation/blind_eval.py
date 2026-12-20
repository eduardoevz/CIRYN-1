"""Evaluador estricto, intervalos de Wilson y sellado SHA-256 de `CIRYN-Eval-Blind-v1` (Fase 18).

La suite ciega vive fuera de Git bajo custodia de una persona (acuerdo #11 A+B). En el
repositorio solo se versionan sus metadatos: la huella SHA-256 y el número de preguntas.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

# Claves que delatarían preguntas en claro dentro de los metadatos versionados en Git.
_FORBIDDEN_SEAL_KEYS: frozenset[str] = frozenset({"prompts", "questions", "items"})

# Claves de metadatos de cada pregunta que no aportan texto para la descontaminación.
_NON_TEXT_ITEM_KEYS: frozenset[str] = frozenset(
    {"id", "category", "language", "lang", "role", "tags", "difficulty", "seed"}
)

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _normalize_strict(text: str) -> str:
    """Minúsculas sin acentos, espacios simples y sin puntuación en los bordes."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    collapsed = " ".join(stripped.split())
    start, end = 0, len(collapsed)
    while start < end and unicodedata.category(collapsed[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(collapsed[end - 1]).startswith("P"):
        end -= 1
    return collapsed[start:end].strip()


def _word_boundary_pattern(norm_answer: str) -> re.Pattern[str]:
    # Además de `\w`, un número no puede continuar por separador decimal o de miles:
    # "3" no coincide con "3.14" ni "4" con "4,5".
    return re.compile(rf"(?<!\w)(?<!\d[.,]){re.escape(norm_answer)}(?!\w)(?![.,]\d)")


def answer_matches_strict(
    reply: str,
    expected_answers: Sequence[str],
    *,
    mode: Literal["word_boundary", "exact"] = "word_boundary",
) -> bool:
    """Indica si `reply` contiene alguna respuesta esperada sin coincidencia por subcadena.

    - `word_boundary`: la respuesta normalizada debe aparecer delimitada por bordes de
      palabra o número (`"la"` no coincide con `"helado"`, `"4"` no coincide con `"14"`).
    - `exact`: la respuesta completa normalizada debe ser igual a la esperada.
    """
    if mode not in ("word_boundary", "exact"):
        raise ValueError(f"Modo de coincidencia desconocido: {mode!r}")
    norm_reply = _normalize_strict(reply)
    if not norm_reply:
        return False
    for answer in expected_answers:
        norm_answer = _normalize_strict(answer)
        if not norm_answer:
            continue
        if mode == "exact":
            if norm_reply == norm_answer:
                return True
        elif _word_boundary_pattern(norm_answer).search(norm_reply):
            return True
    return False


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> dict[str, float | int]:
    """Intervalo de confianza de Wilson (por defecto al 95 %) para una proporción binomial."""
    for name, value in (("successes", successes), ("total", total)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} debe ser un entero, recibido {value!r}")
    if total < 0:
        raise ValueError(f"total debe ser >= 0, recibido {total}")
    if not 0 <= successes <= total:
        raise ValueError(f"successes debe cumplir 0 <= successes <= total ({successes}/{total})")
    if not math.isfinite(z) or z <= 0:
        raise ValueError(f"z debe ser un número finito > 0, recibido {z}")
    if total == 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "successes": 0, "total": 0}

    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / total + z2 / (4.0 * total * total))
    return {
        "rate": p_hat,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
        "successes": successes,
        "total": total,
    }


def compute_file_sha256(path: Path) -> str:
    """SHA-256 hexadecimal de un archivo leído en bloques de 1 MiB."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_forbidden_keys(node: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            key_path = f"{path}.{key}" if path else str(key)
            if str(key).lower() in _FORBIDDEN_SEAL_KEYS:
                found.append(key_path)
            found.extend(_find_forbidden_keys(value, key_path))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            found.extend(_find_forbidden_keys(value, f"{path}[{idx}]"))
    return found


def _suite_items(suite: Mapping[str, Any]) -> list[Any]:
    items = suite.get("items")
    if not isinstance(items, list):
        raise ValueError("La suite ciega debe contener una lista `items`")
    return items


def load_sealed_blind_suite(suite_path: Path, *, seal_metadata_path: Path) -> dict[str, Any]:
    """Carga la suite ciega privada solo si coincide con el sello versionado en el repo.

    `seal_metadata_path` es el YAML público (solo `sha256` e `item_count`, nunca preguntas).
    `suite_path` es el archivo privado de la persona custodia, en YAML o JSON con `items`.
    """
    if not seal_metadata_path.exists():
        raise FileNotFoundError(f"Metadatos de sellado no encontrados: {seal_metadata_path}")
    if not suite_path.exists():
        raise FileNotFoundError(f"Suite ciega privada no encontrada: {suite_path}")

    seal = yaml.safe_load(seal_metadata_path.read_text(encoding="utf-8"))
    if not isinstance(seal, Mapping):
        raise ValueError(f"Formato inválido en {seal_metadata_path}: se esperaba un mapeo")
    leaked = _find_forbidden_keys(seal)
    if leaked:
        raise ValueError(
            f"Los metadatos de sellado contienen preguntas en claro ({', '.join(leaked)}); "
            "solo pueden incluir la huella SHA-256 y metadatos"
        )

    expected_sha = seal.get("sha256")
    if not isinstance(expected_sha, str) or not _SHA256_HEX.fullmatch(expected_sha.lower()):
        raise ValueError("Los metadatos de sellado deben incluir `sha256` hexadecimal de 64")
    expected_count = seal.get("item_count")
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        raise ValueError("Los metadatos de sellado deben incluir `item_count` entero")
    if expected_count < 0:
        raise ValueError(f"`item_count` debe ser >= 0, recibido {expected_count}")

    actual_sha = compute_file_sha256(suite_path)
    if actual_sha != expected_sha.lower():
        raise ValueError(
            f"SHA-256 de la suite ciega no coincide con el sello: "
            f"esperado {expected_sha.lower()}, real {actual_sha}"
        )

    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if not isinstance(suite, Mapping):
        raise ValueError(f"Formato inválido en la suite ciega {suite_path}")
    items = _suite_items(suite)
    if len(items) != expected_count:
        raise ValueError(
            f"La suite ciega tiene {len(items)} preguntas y el sello declara {expected_count}"
        )

    loaded = dict(suite)
    loaded["seal_verification"] = {
        "sha256": actual_sha,
        "item_count": expected_count,
        "verified": True,
    }
    return loaded


def _collect_strings(node: Any, out: list[str]) -> None:
    if isinstance(node, str):
        if node.strip():
            out.append(node.strip())
    elif isinstance(node, Mapping):
        for key, value in node.items():
            if str(key).lower() not in _NON_TEXT_ITEM_KEYS:
                _collect_strings(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect_strings(value, out)


def extract_blind_eval_texts(suite: Mapping[str, Any]) -> list[str]:
    """Devuelve un texto por pregunta (enunciado, contexto, turnos y respuestas) en orden.

    Recorre todos los campos de texto de cada pregunta salvo los de metadatos (`id`,
    `category`, `language`...) para no depender de nombres de campo aún no cerrados.
    """
    texts: list[str] = []
    for item in _suite_items(suite):
        parts: list[str] = []
        _collect_strings(item, parts)
        if parts:
            texts.append("\n".join(parts))
    return texts
