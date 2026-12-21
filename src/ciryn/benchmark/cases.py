"""Casos y configuración del benchmark, sin depender del modelo que se evalúa.

Un caso puede venir de las suites históricas (`prompts`), de la suite ciega (`items`) o de los
archivos nuevos (`cases`). Todos se convierten a `BenchCase`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ciryn.benchmark.system import SystemSpec
from ciryn.inference.chat_manager import format_rag_context_prompt

Language = Literal["es", "en"]
CheckKind = Literal["answer", "abstention", "language", "format", "none"]
SuiteKind = Literal["chat", "completion"]

# Cambia si cambia la forma de puntuar: dos resultados solo se comparan con la misma versión.
SCORING_VERSION = 1

_CASE_LIST_KEYS = ("cases", "items", "prompts")


class SuiteSpec(BaseModel):
    """Archivo de casos incluido en una versión del benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    path: Path
    kind: SuiteKind = "chat"


class DecodingSpec(BaseModel):
    """Parámetros de generación, iguales para todos los modelos."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_new_tokens: int = Field(ge=1, le=384)
    temperature: float = Field(ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=8)


class GroupGoal(BaseModel):
    """Meta de cantidad para un grupo de categorías (por ejemplo, coherencia)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    categories: tuple[str, ...] = Field(min_length=1)
    minimum: int = Field(ge=1)


class Goals(BaseModel):
    """Cantidades mínimas que debe tener la versión del benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    languages: dict[Language, int] = Field(default_factory=dict)
    groups: dict[str, GroupGoal] = Field(default_factory=dict)


class BenchmarkConfig(BaseModel):
    """Versión cerrada del benchmark: casos, semillas, instrucciones y generación."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    system_prompt_es: str = Field(min_length=1)
    system_prompt_en: str = Field(min_length=1)
    decoding: dict[SuiteKind, DecodingSpec]
    checks: dict[str, CheckKind] = Field(default_factory=dict)
    suites: tuple[SuiteSpec, ...] = Field(min_length=1)
    goals: Goals = Field(default_factory=Goals)
    system: SystemSpec = Field(default_factory=SystemSpec)
    # Documentos por idioma para medir bits por byte.
    text_documents: int = Field(default=200, ge=1)


@dataclass(frozen=True)
class BenchCase:
    """Un caso listo para ejecutar en cualquier modelo."""

    case_id: str
    suite: str
    kind: SuiteKind
    category: str
    language: Language
    input_language: Language
    messages: tuple[tuple[str, str], ...]
    check: CheckKind
    expected: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    max_words: int | None = None
    list_items: int | None = None
    difficulty: int | None = None
    min_context: int = 0

    @property
    def last_user_message(self) -> str:
        return self.messages[-1][1]


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Lee y valida el YAML de una versión del benchmark."""
    if not path.exists():
        raise FileNotFoundError(f"Configuración del benchmark no encontrada: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or "benchmark" not in raw:
        raise ValueError(f"{path} debe tener una sección `benchmark`")
    return BenchmarkConfig.model_validate(raw["benchmark"])


def _language(value: Any, case_id: str) -> Language:
    text = str(value).lower()
    if text == "es":
        return "es"
    if text == "en":
        return "en"
    raise ValueError(f"El caso {case_id!r} necesita `language` 'es' o 'en', tiene {value!r}")


def _input_language(item: Mapping[str, Any], case_id: str, language: Language) -> Language:
    if item.get("input_lang") is not None:
        return _language(item["input_lang"], case_id)
    # Las suites históricas indican el cambio de idioma solo en el identificador.
    if "es_to_en" in case_id:
        return "es"
    if "en_to_es" in case_id:
        return "en"
    return language


def _texts(item: Mapping[str, Any], keys: Sequence[str], case_id: str) -> tuple[str, ...]:
    for key in keys:
        value = item.get(key)
        if value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"El caso {case_id!r} debe tener `{key}` como lista de textos")
        return tuple(v for v in value if v.strip())
    return ()


def _positive_int(item: Mapping[str, Any], key: str, case_id: str) -> int | None:
    value: Any = item.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"El caso {case_id!r} debe tener `{key}` como entero >= 1")
    return int(value)


def _messages(
    item: Mapping[str, Any], case_id: str, input_language: Language
) -> tuple[tuple[str, str], ...]:
    raw = item.get("messages")
    if raw is None:
        question = item.get("prompt", item.get("question"))
        raw = [{"role": "user", "content": question}]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"El caso {case_id!r} no tiene mensajes")
    turns: list[tuple[str, str]] = []
    for msg in raw:
        content = msg.get("content") if isinstance(msg, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"El caso {case_id!r} tiene un mensaje vacío")
        turns.append((str(msg.get("role", "user")), content))
    if turns[-1][0] != "user":
        raise ValueError(f"El caso {case_id!r} debe terminar con un mensaje del usuario")
    context = item.get("context")
    if isinstance(context, str) and context.strip():
        question = format_rag_context_prompt(turns[-1][1], context, language=input_language)
        turns[-1] = ("user", question)
    return tuple(turns)


def _case_from_item(
    item: Any, *, suite: str, checks: Mapping[str, CheckKind], position: int
) -> BenchCase:
    if not isinstance(item, Mapping):
        raise ValueError(f"El caso {position} de {suite!r} no es un mapeo")
    case_id = item.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"El caso {position} de {suite!r} no tiene `id` de texto")
    language = _language(
        item.get("language", item.get("lang", item.get("expected_lang"))), case_id
    )
    input_language = _input_language(item, case_id, language)
    category = str(item.get("category", "unknown"))
    expected = _texts(item, ("expected_answers", "expected_keywords"), case_id)
    max_words = _positive_int(item, "max_words", case_id)
    list_items = _positive_int(item, "list_items", case_id)

    check: CheckKind
    if item.get("check") is not None:
        check = item["check"]
        if check not in ("answer", "abstention", "language", "format", "none"):
            raise ValueError(f"El caso {case_id!r} tiene un `check` desconocido: {check!r}")
    elif category in checks:
        check = checks[category]
    elif expected:
        check = "answer"
    else:
        check = "format" if max_words or list_items else "none"
    if check == "answer" and not expected:
        raise ValueError(f"El caso {case_id!r} necesita `expected_answers`")
    if check == "format" and not (max_words or list_items):
        raise ValueError(f"El caso {case_id!r} necesita `max_words` o `list_items`")

    return BenchCase(
        case_id=case_id,
        suite=suite,
        kind="chat",
        category=category,
        language=language,
        input_language=input_language,
        messages=_messages(item, case_id, input_language),
        check=check,
        expected=expected,
        forbidden=_texts(item, ("forbidden_answers",), case_id),
        max_words=max_words,
        list_items=list_items,
        difficulty=_positive_int(item, "difficulty", case_id),
        min_context=_positive_int(item, "min_context", case_id) or 0,
    )


def _completion_cases(raw: Mapping[str, Any], suite: str) -> list[BenchCase]:
    """Frases para continuar: `prompts_es` y `prompts_en`, como en `base_eval.yaml`."""
    section = raw.get("evaluation", raw)
    languages: tuple[Language, ...] = ("es", "en")
    cases: list[BenchCase] = []
    for language in languages:
        for idx, text in enumerate(section.get(f"prompts_{language}") or [], start=1):
            cases.append(
                BenchCase(
                    case_id=f"{suite}_{language}_{idx:02d}",
                    suite=suite,
                    kind="completion",
                    category="completion",
                    language=language,
                    input_language=language,
                    messages=(("user", str(text)),),
                    check="none",
                )
            )
    return cases


def parse_suite(
    raw: Mapping[str, Any],
    *,
    name: str,
    kind: SuiteKind = "chat",
    checks: Mapping[str, CheckKind] | None = None,
) -> list[BenchCase]:
    """Convierte una suite ya leída en casos y comprueba que los `id` no se repitan."""
    if kind == "completion":
        cases = _completion_cases(raw, name)
    else:
        items = next((raw[key] for key in _CASE_LIST_KEYS if key in raw), None)
        if not isinstance(items, list):
            raise ValueError(f"La suite {name!r} necesita una lista {' / '.join(_CASE_LIST_KEYS)}")
        cases = [
            _case_from_item(item, suite=name, checks=checks or {}, position=pos)
            for pos, item in enumerate(items)
        ]
    if not cases:
        raise ValueError(f"La suite {name!r} no tiene casos")
    _reject_duplicates(cases)
    return cases


def _reject_duplicates(cases: Sequence[BenchCase]) -> None:
    repeated = [cid for cid, n in Counter(c.case_id for c in cases).items() if n > 1]
    if repeated:
        raise ValueError(f"Casos con `id` repetido: {', '.join(sorted(repeated)[:5])}")


def content_sha256(payload: Any) -> str:
    """Huella del contenido, que no cambia con los comentarios ni con los saltos de línea."""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_suites(
    config: BenchmarkConfig, repo_root: Path
) -> tuple[list[BenchCase], dict[str, str]]:
    """Carga todos los casos de la versión y la huella de cada suite."""
    cases: list[BenchCase] = []
    hashes: dict[str, str] = {}
    for spec in config.suites:
        path = spec.path if spec.path.is_absolute() else repo_root / spec.path
        if not path.exists():
            raise FileNotFoundError(f"Suite no encontrada: {spec.path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Formato inválido en {spec.path}")
        if spec.name in hashes:
            raise ValueError(f"Suite repetida: {spec.name!r}")
        cases.extend(parse_suite(raw, name=spec.name, kind=spec.kind, checks=config.checks))
        hashes[spec.name] = content_sha256(raw)
    _reject_duplicates(cases)
    return cases, hashes


def benchmark_fingerprint(config: BenchmarkConfig, suite_hashes: Mapping[str, str]) -> str:
    """Huella de lo que afecta a la calidad: casos, semillas, generación y puntuación.

    Las condiciones de rendimiento no entran: se comprueban aparte, junto con el equipo.
    """
    return content_sha256(
        {
            "scoring": SCORING_VERSION,
            "version": config.version,
            "seeds": list(config.seeds),
            "system_prompts": [config.system_prompt_es, config.system_prompt_en],
            "decoding": {k: v.model_dump() for k, v in config.decoding.items()},
            "checks": dict(config.checks),
            "suites": dict(suite_hashes),
        }
    )


def count_against_goals(cases: Sequence[BenchCase], goals: Goals) -> dict[str, Any]:
    """Cuenta los casos conversacionales por idioma y grupo, y cuántos faltan para la meta.

    Las frases para continuar no cuentan. `without_rule` lista las categorías que ninguna regla
    puntúa sola, es decir, las que dependen de revisión humana.
    """
    chat = [c for c in cases if c.kind == "chat"]
    by_language = Counter(c.language for c in chat)
    by_category = Counter(c.category for c in chat)

    def row(have: int, minimum: int) -> dict[str, int]:
        return {"have": have, "minimum": minimum, "missing": max(0, minimum - have)}

    return {
        "chat_cases": len(chat),
        "completion_cases": len(cases) - len(chat),
        "languages": {
            lang: row(by_language[lang], minimum) for lang, minimum in goals.languages.items()
        },
        "groups": {
            name: row(sum(by_category[c] for c in goal.categories), goal.minimum)
            for name, goal in goals.groups.items()
        },
        "categories": dict(sorted(by_category.items())),
        "without_rule": dict(
            sorted(Counter(c.category for c in chat if c.check == "none").items())
        ),
    }
