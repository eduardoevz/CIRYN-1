"""Evaluador estricto, intervalos de Wilson y sellado SHA-256 de `CIRYN-Eval-Blind-v1` (Fase 18).

La suite ciega vive fuera de Git bajo custodia de una persona (acuerdo #11 A+B). En el
repositorio solo se versionan sus metadatos: la huella SHA-256 y el número de preguntas.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
import statistics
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
    forbidden_answers: Sequence[str] | None = None,
) -> bool:
    """Indica si `reply` contiene alguna respuesta esperada sin coincidencia por subcadena.

    - `word_boundary`: la respuesta normalizada debe aparecer delimitada por bordes de
      palabra o número (`"la"` no coincide con `"helado"`, `"4"` no coincide con `"14"`).
    - `exact`: la respuesta completa normalizada debe ser igual a la esperada.

    Si `reply` coincide, con el mismo `mode`, con algún término de `forbidden_answers`,
    devuelve `False` aunque también contenga una respuesta esperada: así no se premia
    enumerar varias opciones (`"Pacífico y Atlántico"`).
    """
    if mode not in ("word_boundary", "exact"):
        raise ValueError(f"Modo de coincidencia desconocido: {mode!r}")
    norm_reply = _normalize_strict(reply)
    if not norm_reply:
        return False
    if forbidden_answers and _matches_any(norm_reply, forbidden_answers, mode):
        return False
    return _matches_any(norm_reply, expected_answers, mode)


def _matches_any(
    norm_reply: str, answers: Sequence[str], mode: Literal["word_boundary", "exact"]
) -> bool:
    for answer in answers:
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


def _answer_list(item: Mapping[str, Any], key: str, item_id: str, *, required: bool) -> list[str]:
    value = item.get(key)
    if value is None and not required:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"La pregunta {item_id!r} debe tener `{key}` como lista de textos")
    if required and not any(_normalize_strict(v) for v in value):
        raise ValueError(f"La pregunta {item_id!r} no tiene ninguna respuesta en `{key}`")
    return list(value)


def _item_language(item: Mapping[str, Any]) -> str:
    return str(item.get("language", item.get("lang", "unknown")))


def _seed_rates_summary(successes_by_seed: Mapping[int, int], total: int) -> dict[str, Any]:
    per_seed = {
        str(seed): wilson_confidence_interval(ok, total)
        for seed, ok in sorted(successes_by_seed.items())
    }
    pooled = wilson_confidence_interval(
        sum(successes_by_seed.values()), total * len(successes_by_seed)
    )
    return {"items": total, "per_seed": per_seed, "pooled": pooled}


def evaluate_blind_suite_results(
    suite: Mapping[str, Any],
    responses_by_seed: Mapping[int, Mapping[str, str]],
    *,
    mode: Literal["word_boundary", "exact"] = "word_boundary",
) -> dict[str, Any]:
    """Evalúa las respuestas de varias semillas sobre la suite ciega con `answer_matches_strict`.

    `responses_by_seed` es `{semilla: {id_pregunta: respuesta}}` y debe cubrir exactamente
    las preguntas de la suite en cada semilla (ni faltan ni sobran). Cada pregunta necesita
    `id`, `expected_answers` y, opcionalmente, `forbidden_answers`, `category` y `language`.

    Devuelve Wilson al 95 % por semilla (`per_seed`) y acumulado (`pooled`), la media y la
    desviación típica muestral (`ddof=1`, `0.0` con una sola semilla) de la exactitud por
    semilla, `agreement_rate` (fracción de preguntas en que todas las semillas aciertan o
    todas fallan) y el desglose por `category` y `language`. `item_results` lleva solo el
    id y el acierto: el informe no contiene preguntas ni respuestas en claro.
    """
    if mode not in ("word_boundary", "exact"):
        raise ValueError(f"Modo de coincidencia desconocido: {mode!r}")
    if not responses_by_seed:
        raise ValueError("Se necesita al menos una semilla en `responses_by_seed`")
    seeds = sorted(responses_by_seed)
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"Las semillas deben ser enteros, recibido {seed!r}")

    items: list[tuple[str, str, str, list[str], list[str]]] = []
    seen_ids: set[str] = set()
    for idx, raw_item in enumerate(_suite_items(suite)):
        if not isinstance(raw_item, Mapping):
            raise ValueError(f"La pregunta en la posición {idx} no es un mapeo")
        item_id = raw_item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"La pregunta en la posición {idx} no tiene `id` de texto")
        if item_id in seen_ids:
            raise ValueError(f"`id` duplicado en la suite ciega: {item_id!r}")
        seen_ids.add(item_id)
        expected = _answer_list(raw_item, "expected_answers", item_id, required=True)
        forbidden = _answer_list(raw_item, "forbidden_answers", item_id, required=False)
        category = str(raw_item.get("category", "unknown"))
        items.append((item_id, category, _item_language(raw_item), expected, forbidden))

    for seed in seeds:
        replies = responses_by_seed[seed]
        missing = sorted(seen_ids - set(replies))
        extra = sorted(set(replies) - seen_ids)
        if missing or extra:
            raise ValueError(
                f"Las respuestas de la semilla {seed} no cubren la suite: "
                f"faltan {len(missing)} ({missing[:5]}), sobran {len(extra)} ({extra[:5]})"
            )
        for item_id in seen_ids:
            if not isinstance(replies[item_id], str):
                raise TypeError(f"La respuesta a {item_id!r} (semilla {seed}) no es texto")

    successes: dict[int, int] = dict.fromkeys(seeds, 0)
    group_hits: dict[str, dict[str, dict[int, int]]] = {"category": {}, "language": {}}
    group_totals: dict[str, dict[str, int]] = {"category": {}, "language": {}}
    item_results: list[dict[str, Any]] = []
    agreed = 0
    for item_id, category, language, expected, forbidden in items:
        outcomes: list[bool] = []
        for seed in seeds:
            ok = answer_matches_strict(
                responses_by_seed[seed][item_id],
                expected,
                mode=mode,
                forbidden_answers=forbidden,
            )
            outcomes.append(ok)
            successes[seed] += int(ok)
            item_results.append(
                {
                    "item_id": item_id,
                    "category": category,
                    "language": language,
                    "seed": seed,
                    "auto_match": ok,
                }
            )
        agreed += int(len(set(outcomes)) == 1)
        for dim, key in (("category", category), ("language", language)):
            hits = group_hits[dim].setdefault(key, dict.fromkeys(seeds, 0))
            for seed, ok in zip(seeds, outcomes, strict=True):
                hits[seed] += int(ok)
            group_totals[dim][key] = group_totals[dim].get(key, 0) + 1

    n_items = len(items)
    summary = _seed_rates_summary(successes, n_items)
    seed_rates = [float(summary["per_seed"][str(seed)]["rate"]) for seed in seeds]
    return {
        "mode": mode,
        "seeds": seeds,
        "item_count": n_items,
        "per_seed": summary["per_seed"],
        "pooled": summary["pooled"],
        "seed_mean_accuracy": statistics.fmean(seed_rates),
        "seed_std_accuracy": statistics.stdev(seed_rates) if len(seed_rates) > 1 else 0.0,
        "seed_std_ddof": 1,
        "agreement_rate": agreed / n_items if n_items else 0.0,
        "by_category": {
            key: _seed_rates_summary(hits, group_totals["category"][key])
            for key, hits in sorted(group_hits["category"].items())
        },
        "by_language": {
            key: _seed_rates_summary(hits, group_totals["language"][key])
            for key, hits in sorted(group_hits["language"].items())
        },
        "item_results": item_results,
    }


HUMAN_RUBRIC_COLUMNS: tuple[str, ...] = (
    "item_id",
    "category",
    "language",
    "seed",
    "prompt",
    "reply",
    "auto_match",
    "human_content",
    "human_language",
    "human_format",
    "human_notes",
)
_RUBRIC_INPUT_COLUMNS = HUMAN_RUBRIC_COLUMNS[:7]


def write_human_rubric_csv(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Escribe la hoja CSV (UTF-8, `\\n`) para la rúbrica humana de la evaluación ciega.

    Cada fila necesita `item_id`, `category`, `language`, `seed`, `prompt`, `reply` y
    `auto_match`. Las columnas `human_content`, `human_language` y `human_format` (0 a 2
    puntos cada una, ADR-014) y `human_notes` se dejan vacías para rellenarlas a mano. La
    hoja contiene las preguntas en claro: es un archivo privado de la persona custodia y
    nunca se versiona.
    """
    for idx, row in enumerate(rows):
        missing = [col for col in _RUBRIC_INPUT_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"La fila {idx} de la rúbrica no tiene {', '.join(missing)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(HUMAN_RUBRIC_COLUMNS)
        for row in rows:
            auto = row["auto_match"]
            auto_cell = ("true" if auto else "false") if isinstance(auto, bool) else str(auto)
            writer.writerow(
                [
                    str(row["item_id"]),
                    str(row["category"]),
                    str(row["language"]),
                    str(row["seed"]),
                    str(row["prompt"]),
                    str(row["reply"]),
                    auto_cell,
                    *[""] * (len(HUMAN_RUBRIC_COLUMNS) - len(_RUBRIC_INPUT_COLUMNS)),
                ]
            )
    tmp_path.replace(output_path)
    return output_path
