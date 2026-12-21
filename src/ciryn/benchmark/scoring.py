"""Puntuación de respuestas: acierto, idioma, repetición y bucles.

Las medidas de repetición usan palabras y no tokens, para poder comparar modelos con
tokenizadores distintos.
"""

from __future__ import annotations

import re

from ciryn.benchmark.cases import BenchCase
from ciryn.data.language import detect_document_language
from ciryn.evaluation.blind_eval import answer_matches_strict
from ciryn.evaluation.factual_eval import is_abstention_response
from ciryn.evaluation.generation_metrics import compute_distinct_n, compute_ngram_repetition

# Con menos caracteres, el detector de idioma no es fiable ("1911.", "París.").
MIN_CHARS_FOR_LANGUAGE = 25

_WORD = re.compile(r"\w+")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)


def split_words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def has_loop(words: list[str], *, max_phrase: int = 8, repeats: int = 3) -> bool:
    """Indica si una frase de hasta `max_phrase` palabras se repite `repeats` veces seguidas."""
    for size in range(1, max_phrase + 1):
        # `run` palabras seguidas iguales a la de `size` posiciones antes = frase repetida.
        run = 0
        for idx in range(size, len(words)):
            run = run + 1 if words[idx] == words[idx - size] else 0
            if run >= size * (repeats - 1):
                return True
    return False


def text_metrics(text: str) -> dict[str, float | int | bool]:
    """Repetición, diversidad y bucles de una respuesta."""
    words = split_words(text)
    vocabulary: dict[str, int] = {}
    ids = [vocabulary.setdefault(word, len(vocabulary)) for word in words]
    return {
        "words": len(words),
        "rep_2": round(compute_ngram_repetition(ids, 2), 4),
        "rep_4": round(compute_ngram_repetition(ids, 4), 4),
        "distinct_2": round(compute_distinct_n(ids, 2), 4),
        "loop": has_loop(words),
    }


def language_matches(text: str, language: str) -> bool | None:
    """Indica si la respuesta está en el idioma pedido, o `None` si es demasiado corta."""
    if len(text.strip()) < MIN_CHARS_FOR_LANGUAGE:
        return None
    return detect_document_language(text)[0] == language


def _format_ok(case: BenchCase, reply: str) -> bool:
    if case.max_words is not None and len(split_words(reply)) > case.max_words:
        return False
    return case.list_items is None or len(_LIST_ITEM.findall(reply)) == case.list_items


def score_reply(case: BenchCase, reply: str) -> bool | None:
    """Acierto de una respuesta, o `None` si el caso no tiene una regla automática."""
    if case.check == "none":
        return None
    if not reply.strip():
        return False
    if not _format_ok(case, reply):
        return False
    if case.check == "answer":
        return answer_matches_strict(reply, case.expected, forbidden_answers=case.forbidden)
    if case.check == "abstention":
        return is_abstention_response(reply, language=case.language)
    if case.check == "language":
        # Aquí el idioma es lo que se pregunta, así que las respuestas cortas también cuentan.
        return detect_document_language(reply)[0] == case.language
    return True
