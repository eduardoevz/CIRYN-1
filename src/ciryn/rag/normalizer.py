"""Normalización bilingüe ES/EN, compuerta anti-ruido y sanitización segura de consultas FTS5."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from ciryn.inference.chat_manager import (
    RAG_CONTEXT_OPEN_EN,
    RAG_CONTEXT_OPEN_ES,
)

# Stopwords ligeras ES/EN preservando sustantivos factuales clave (capital, planeta, agua, etc.)
STOPWORDS_ES: frozenset[str] = frozenset(
    {
        "a",
        "acerca",
        "ahi",
        "al",
        "algo",
        "algunas",
        "algunos",
        "ante",
        "antes",
        "aqui",
        "asi",
        "aun",
        "bajo",
        "bien",
        "buen",
        "buena",
        "buenas",
        "bueno",
        "buenos",
        "cada",
        "casi",
        "como",
        "con",
        "contra",
        "cual",
        "cuales",
        "cuando",
        "cuanta",
        "cuantas",
        "cuanto",
        "cuantos",
        "da",
        "dame",
        "dar",
        "de",
        "del",
        "desde",
        "dia",
        "dias",
        "dice",
        "dime",
        "donde",
        "el",
        "ella",
        "ellas",
        "ello",
        "ellos",
        "en",
        "encuentra",
        "encuentran",
        "entre",
        "era",
        "eran",
        "eres",
        "es",
        "esa",
        "esas",
        "ese",
        "eso",
        "esos",
        "esta",
        "estaba",
        "estan",
        "estas",
        "este",
        "esto",
        "estos",
        "estoy",
        "explica",
        "explicame",
        "favor",
        "fue",
        "fueron",
        "gracias",
        "ha",
        "haber",
        "habia",
        "hace",
        "hacer",
        "hacia",
        "han",
        "hasta",
        "hay",
        "he",
        "hola",
        "hoy",
        "la",
        "las",
        "le",
        "les",
        "llama",
        "llaman",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "mis",
        "mucha",
        "muchas",
        "mucho",
        "muchos",
        "muy",
        "nada",
        "ni",
        "no",
        "noches",
        "nos",
        "nuestra",
        "nuestro",
        "o",
        "otra",
        "otras",
        "otro",
        "otros",
        "para",
        "pero",
        "poco",
        "poder",
        "podria",
        "podrias",
        "por",
        "porque",
        "puede",
        "pueden",
        "puedes",
        "que",
        "quien",
        "quienes",
        "quiero",
        "saber",
        "se",
        "sea",
        "segun",
        "sera",
        "seran",
        "si",
        "sido",
        "siempre",
        "sin",
        "sobre",
        "solo",
        "somos",
        "son",
        "soy",
        "su",
        "sus",
        "tal",
        "tambien",
        "tan",
        "tardes",
        "te",
        "tenemos",
        "tener",
        "tengo",
        "ti",
        "tiene",
        "tienen",
        "toda",
        "todas",
        "todo",
        "todos",
        "tu",
        "tus",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "usted",
        "ustedes",
        "va",
        "van",
        "ver",
        "vez",
        "y",
        "ya",
        "yo",
    }
)

STOPWORDS_EN: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "explain",
        "few",
        "for",
        "found",
        "from",
        "further",
        "give",
        "good",
        "had",
        "has",
        "have",
        "having",
        "he",
        "hello",
        "her",
        "here",
        "hers",
        "hey",
        "hi",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "let",
        "located",
        "many",
        "may",
        "me",
        "might",
        "more",
        "morning",
        "most",
        "much",
        "must",
        "my",
        "name",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "one",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "please",
        "same",
        "say",
        "should",
        "she",
        "so",
        "some",
        "such",
        "tell",
        "than",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "today",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

ALL_STOPWORDS: frozenset[str] = STOPWORDS_ES | STOPWORDS_EN

_LANGUAGE_SWITCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bresponde(?:\s+\w+){0,2}\s+en\s+(?:ingles|espanol)\b"),
    re.compile(r"\bcontestame(?:\s+\w+){0,2}\s+en\s+(?:ingles|espanol)\b"),
    re.compile(r"\bescribe\s+tu\s+respuesta\s+en\s+(?:ingles|espanol)\b"),
    re.compile(r"\bcambia\s+al\s+(?:ingles|espanol)\b"),
    re.compile(r"\btraduce\b"),
    re.compile(r"\breply(?:\s+\w+){0,2}\s+in\s+(?:spanish|english)\b"),
    re.compile(r"\banswer(?:\s+\w+){0,2}\s+in\s+(?:spanish|english)\b"),
    re.compile(r"\bwrite\s+your\s+response\s+in\s+(?:spanish|english)\b"),
    re.compile(r"\bswitch\s+to\s+(?:spanish|english)\b"),
    re.compile(r"\btranslate\b"),
)

_PERSONAL_MEMORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmi\s+(?:nombre|color|ciudad|comida|mascota|numero|clave)\b"),
    re.compile(r"\bme\s+llamo\b"),
    re.compile(r"\brecuerda\s+que\b"),
    re.compile(r"\bmy\s+(?:name|favorite|favourite|city|pet|number|code)\b"),
    re.compile(r"\bremember\s+that\b"),
    re.compile(r"\bplease\s+remember\b"),
)

_GREETING_ONLY_RE = re.compile(
    r"^(?:hola(?:\s+(?:como\s+estas|que\s+tal|buenos\s+dias|buenas\s+tardes|buenas\s+noches))?|"
    r"buenos\s+dias|buenas\s+tardes|buenas\s+noches|que\s+tal|como\s+estas|"
    r"gracias|muchas\s+gracias|adios|hasta\s+luego|"
    r"(?:hello|hi|hey)(?:\s+(?:how\s+are\s+you|there))?|"
    r"good\s+morning|good\s+afternoon|good\s+evening|how\s+are\s+you|"
    r"thanks|thank\s+you|bye|goodbye)$"
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_KEEP_SHORT_TOKENS: frozenset[str] = frozenset(
    {"h2o", "co2", "o2", "n2", "fe", "au", "ag", "cu", "na", "ph", "ia", "ai"}
)


def strip_diacritics_lower(text: str) -> str:
    """Normaliza Unicode a NFD, elimina diacríticos y pasa a minúsculas."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_search_text(text: str) -> str:
    """Devuelve texto alfanumérico normalizado sin acentos ni signos de puntuación."""
    cleaned = strip_diacritics_lower(text)
    tokens = _TOKEN_RE.findall(cleaned)
    return " ".join(tokens)


def extract_query_terms(
    query: str,
    *,
    language: Literal["es", "en", "auto"] = "auto",
    max_terms: int = 10,
) -> list[str]:
    """Extrae términos informativos únicos y seguros para consulta FTS5."""
    cleaned = strip_diacritics_lower(query)
    raw_tokens = _TOKEN_RE.findall(cleaned)
    if language == "es":
        stopwords = STOPWORDS_ES
    elif language == "en":
        stopwords = STOPWORDS_EN
    else:
        stopwords = ALL_STOPWORDS

    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen or tok in stopwords:
            continue
        if len(tok) < 3 and tok not in _KEEP_SHORT_TOKENS:
            continue
        # Evitar números sueltos de 1 dígito (p. ej. "ciryn-1" ya retiene "ciryn")
        if tok.isdigit() and len(tok) < 2:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= max_terms:
            break
    return terms


def should_skip_retrieval(query: str) -> str | None:
    """Devuelve una razón de omisión si la consulta no debe disparar recuperación RAG."""
    stripped = query.strip()
    if not stripped:
        return "empty_query"
    if RAG_CONTEXT_OPEN_ES in stripped or RAG_CONTEXT_OPEN_EN in stripped:
        return "already_has_context"

    norm = normalize_search_text(stripped)
    if not norm or _GREETING_ONLY_RE.match(norm):
        return "greeting_or_casual"

    for pat in _LANGUAGE_SWITCH_PATTERNS:
        if pat.search(norm):
            return "language_switch_directive"

    for pat in _PERSONAL_MEMORY_PATTERNS:
        if pat.search(norm):
            return "personal_memory_turn"

    terms = extract_query_terms(stripped, language="auto")
    if not terms:
        return "insufficient_terms"
    return None


def build_fts5_match_query(
    terms: Sequence[str],
    *,
    operator: Literal["AND", "OR"] = "AND",
) -> str:
    """Construye una expresión FTS5 MATCH sanitizada inmune a inyección o operadores reservados.

    Cada token se filtra estrictamente a `[a-z0-9]+` y se envuelve entre comillas dobles FTS5.
    """
    safe_tokens: list[str] = []
    for raw in terms:
        cleaned = "".join(_TOKEN_RE.findall(strip_diacritics_lower(raw)))
        if cleaned:
            safe_tokens.append(f'"{cleaned}"')
    if not safe_tokens:
        return ""
    joiner = " AND " if operator == "AND" else " OR "
    return joiner.join(safe_tokens)
