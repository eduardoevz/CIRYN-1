"""Construcción auditable del corpus `sft_v3` (Fase 20, Act. 20.2).

Parte de la receta `polish` de `prepare_sft_v2.py` (base de `v2_c3`), sustituye su conversación
por 2,500 ejemplos únicos de `sft_v1` y agrega lectura de 2 a 6 oraciones. `val_es.jsonl` y
`val_en.jsonl` forman `val_sft_dev`. `train` no comparte 13
palabras seguidas con `val`/`test` del preentrenamiento ni repite preguntas de `val`/`test` de
`sft_v1` y `sft_v1_stage2`. La suite ciega solo se lee con `--blind-suite`, que corre su
custodio; de ese cruce solo salen conteos.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from datasets import load_dataset

import prepare_sft_v2 as v2
from ciryn.config import load_project_config
from ciryn.data.cleaning import clean_text
from ciryn.data.language import detect_document_language
from ciryn.data.pii import mask_pii
from ciryn.data.sft_dataset import encode_chat_example, identity_repeat_count
from ciryn.evaluation import load_sealed_blind_suite
from ciryn.evaluation.blind_eval import _collect_strings
from ciryn.evaluation.factual_eval import normalize_eval_text
from ciryn.inference.chat_manager import (
    RAG_CONTEXT_CLOSE_EN,
    RAG_CONTEXT_CLOSE_ES,
    RAG_CONTEXT_OPEN_EN,
    RAG_CONTEXT_OPEN_ES,
    format_rag_context_prompt,
)
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.training.tracker import get_git_commit, get_git_dirty_files
from ciryn.utils import configure_logging

SEED = 2003
BASE_SEED = 1444  # semilla de `v2_c3` (EXP-14-SFT-DATA-003)
V1_TRAIN_SHA256 = "09874cfcdab3e6614d968f6a87b6b1fbe5c4ff716d5ce5866652e4f166827d41"
REVISIONS: dict[str, str] = {
    "CarPeAs/squad-es-v2-1-filtrado": "d9c397283fc12133504f37b036c11809e4ac8a04",
    "rajpurkar/squad_v2": "3ffb306f725f7d2ce8394bc1873b24868140c412",
    "AdaMLLab/mlqa_repaired": "7016aba22adc23684ea93556f5e5554aa0ab963f",
    "google/xquad": "51adfef1c1287aab1d2d91b5bead9bcfb9c68583",
}
LICENSES: dict[str, str] = {
    "squad_es_v2": "CC BY 4.0",
    "squad_v2_en": "CC BY-SA 4.0",
    "mlqa_es": "CC BY-SA 3.0",
    "xquad_es": "CC BY-SA 4.0",
    "xquad_en": "CC BY-SA 4.0",
}
SOURCE_LANGUAGE: dict[str, Literal["es", "en"]] = {
    "squad_es_v2": "es",
    "mlqa_es": "es",
    "xquad_es": "es",
    "squad_v2_en": "en",
    "xquad_en": "en",
}

CONVERSATION_TARGETS = {"es": 1375, "en": 1125}
VAL_CONVERSATION_TARGETS = {"es": 80, "en": 80}
MAX_SINGLE_TOKENS = 96
MAX_MULTI_TOKENS = 128
TRAIN_ANSWERABLE = {
    "squad_es_v2": 110,
    "mlqa_es": 110,
    "xquad_es": 110,
    "squad_v2_en": 135,
    "xquad_en": 135,
}
TRAIN_UNANSWERABLE = {"squad_es_v2": 110, "squad_v2_en": 90}
VAL_ANSWERABLE = {
    "squad_es_v2": 27,
    "mlqa_es": 27,
    "xquad_es": 26,
    "squad_v2_en": 40,
    "xquad_en": 40,
}
VAL_UNANSWERABLE = {"squad_es_v2": 40, "squad_v2_en": 40}

POSITIONS = ("start", "middle", "end")
MIN_SENTENCES, MAX_SENTENCES = 2, 6
MAX_QA_PER_PASSAGE = 3  # por pasaje y tipo (con respuesta / sin respuesta)
MAX_SUPERVISED_TOKENS = 96
BLIND_SEAL = Path("configs/eval/blind_eval_v1.yaml")
BLIND_NGRAM = 8
PRETRAIN_DIR = Path("data/tokenized/v2")
PRETRAIN_SPLITS = ("val_es", "val_en", "test_es", "test_en")
# Las fichas salen de `sft_v1` y estas dos describen al modelo anterior.
IDENTITY_REPLIES = {
    "¿Cuántos parámetros tienes?": "Soy CIRYN-1 en su variante Base, un Transformer "
    "Decoder-only de aproximadamente 50.7 millones de parámetros.",
    "How many parameters do you have?": "I am CIRYN-1 Base, a Decoder-only Transformer with "
    "roughly 50.7 million parameters.",
}
BLIND_ANSWER_KEYS = frozenset({"expected_answers", "forbidden_answers"})
ABBREVIATION_RE = re.compile(r"(?:\b(?:Sr|Sra|Dr|Dra|St|Mr|Mrs|Ms|Jr|vs|No)|\b[A-ZÁÉÍÓÚÑ])\.$")


@dataclass(frozen=True)
class QA:
    qid: str
    question: str
    answer: str | None
    answer_start: int


@dataclass(frozen=True)
class Passage:
    source: str
    context: str
    qas: tuple[QA, ...]

    @property
    def ids(self) -> frozenset[str]:
        """Ids de sus preguntas: SQuAD y XQuAD los conservan entre español e inglés."""
        return frozenset(qa.qid for qa in self.qas)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Posiciones `(inicio, fin)` de cada oración, sin cortar abreviaturas ni iniciales."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in v2.SENT_SPLIT_RE.finditer(text):
        next_char = text[match.end() : match.end() + 1]
        if next_char.islower() or ABBREVIATION_RE.search(text[start : match.start()]):
            continue
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _clean(text: str) -> str:
    return " ".join(clean_text(text.replace("\ufeff", "")).split())


def context_keys(context: str) -> set[str]:
    """Oraciones normalizadas de un pasaje, para detectar que aparece en dos splits."""
    keys = set()
    for a, b in split_sentences(context):
        key = normalize_eval_text(mask_pii(_clean(context[a:b]))[0])
        if len(key) >= 20:
            keys.add(key)
    return keys


def keys_of_passages(passages: dict[str, list[Passage]], ids: set[str]) -> set[str]:
    """Oraciones de esos pasajes en todas las fuentes, incluida su versión en el otro idioma."""
    return {
        key
        for source_passages in passages.values()
        for passage in source_passages
        if not passage.ids.isdisjoint(ids)
        for key in context_keys(passage.context)
    }


def pick_window(
    count: int, target: int, position: str | None, rng: random.Random
) -> tuple[int, int] | None:
    """Ventana `[inicio, fin)` de 2 a 6 oraciones con `target` al inicio, medio o final."""
    options: list[tuple[int, int]] = []
    for size in range(MIN_SENTENCES, min(MAX_SENTENCES, count) + 1):
        for start in range(max(0, target - size + 1), min(target, count - size) + 1):
            offset = target - start
            if (
                position is None
                or (position == "start" and offset == 0)
                or (position == "end" and offset == size - 1)
                or (position == "middle" and 0 < offset < size - 1)
            ):
                options.append((start, start + size))
    return rng.choice(options) if options else None


def build_reading_record(
    passage: Passage,
    qa: QA,
    *,
    position: str | None,
    index: int,
    rng: random.Random,
    tokenizer: CIRYNTokenizer,
    system_prompts: dict[str, str],
    max_seq_len: int,
) -> dict[str, Any] | None:
    """Ejemplo de lectura multi-oración o `None` si el par no sirve."""
    language = SOURCE_LANGUAGE[passage.source]
    question = _clean(qa.question)
    if not 10 <= len(question) <= 260:
        return None

    spans = split_sentences(passage.context)
    sentences = [_clean(passage.context[a:b]) for a, b in spans]
    if len(sentences) < MIN_SENTENCES:
        return None

    answer = core = ""
    if qa.answer is None:
        window = pick_window(len(sentences), rng.randrange(len(sentences)), None, rng)
    else:
        answer = _clean(qa.answer).strip(" .;,:")
        if not answer or len(answer) > 180:
            return None
        hits = [i for i, s in enumerate(sentences) if answer.lower() in s.lower()]
        at_offset = [i for i in hits if spans[i][0] <= qa.answer_start < spans[i][1]]
        # Sin oración en el offset anotado, solo vale una coincidencia única.
        if not at_offset and len(hits) != 1:
            return None
        target = (at_offset or hits)[0]
        core = sentences[target]
        if not 30 <= len(core) <= 240 or core.endswith(("?", "!", ":")):
            return None
        window = pick_window(len(sentences), target, position, rng)
    if window is None:
        return None

    context, pii_context = mask_pii(" ".join(sentences[window[0] : window[1]]))
    question, pii_question = mask_pii(question)
    if sum(pii_context.values()) + sum(pii_question.values()) > 3:
        return None
    detected, score = detect_document_language(context, snippet_chars=300)
    if detected != language or score < 0.75:
        return None

    if qa.answer is None:
        templates = v2.ES_UNANS_TEMPLATES if language == "es" else v2.EN_UNANS_TEMPLATES
        reply = templates[index % len(templates)]
    else:
        body = mask_pii(core)[0].strip().rstrip(".")
        if answer.lower() not in body.lower():
            return None
        prefix = "Según el contexto" if language == "es" else "Based on the context"
        reply = f"{prefix}: {body}."

    messages = [
        {"role": "system", "content": system_prompts[language]},
        {
            "role": "user",
            "content": format_rag_context_prompt(question, context, language=language),
        },
        {"role": "assistant", "content": reply},
    ]
    encoded = encode_chat_example(
        messages, tokenizer, max_seq_len=max_seq_len, language=language, source=passage.source
    )
    if encoded is None or encoded.num_supervised_tokens > MAX_SUPERVISED_TOKENS:
        return None
    return {
        "id": f"{passage.source}_{qa.qid}",
        "source": passage.source,
        "license": LICENSES[passage.source],
        "language": language,
        "category": "abstention_multi" if qa.answer is None else "extractive_multi",
        "passage_id": min(passage.ids),
        "sentences": window[1] - window[0],
        "answer_position": position if qa.answer is not None else None,
        "messages": messages,
        "total_tokens": len(encoded.input_ids),
        "supervised_tokens": encoded.num_supervised_tokens,
    }


def select_reading(
    passages: Iterable[Passage],
    *,
    quota: int,
    answerable: bool,
    build: Callable[[Passage, QA, str | None, int], dict[str, Any] | None],
    accept: Callable[[Passage, dict[str, Any]], bool],
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Toma `quota` ejemplos (máximo 3 por pasaje y tipo) repartiendo la posición."""
    rows: list[dict[str, Any]] = []
    for passage in passages:
        taken = 0
        for qa in passage.qas:
            if (qa.answer is not None) != answerable:
                continue
            position = POSITIONS[(offset + len(rows)) % 3] if answerable else None
            record = build(passage, qa, position, offset + len(rows))
            if record is None or not accept(passage, record):
                continue
            rows.append(record)
            taken += 1
            if len(rows) == quota:
                return rows
            if taken == MAX_QA_PER_PASSAGE:
                break
    raise RuntimeError(f"Solo hay {len(rows)} de {quota} ejemplos de lectura.")


def split_rag_prompt(content: str) -> tuple[str, str] | None:
    """Separa `(contexto, pregunta)` de un turno con el formato de `format_rag_context_prompt`."""
    for opening, closing, label in (
        (RAG_CONTEXT_OPEN_ES, RAG_CONTEXT_CLOSE_ES, "Pregunta:"),
        (RAG_CONTEXT_OPEN_EN, RAG_CONTEXT_CLOSE_EN, "Question:"),
    ):
        if content.startswith(opening) and closing in content:
            context, question = content[len(opening) :].split(closing, 1)
            return context.strip(), question.strip().removeprefix(label).strip()
    return None


def _user_texts(record: dict[str, Any]) -> list[str]:
    return [str(m["content"]) for m in record["messages"] if m["role"] == "user"]


def _rag_parts(records: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    return [p for r in records for text in _user_texts(r) if (p := split_rag_prompt(text))]


def is_blocked(
    record: dict[str, Any], texts: set[str], ngrams: set[tuple[str, ...]]
) -> bool:
    """Algún turno de usuario, su contexto o su pregunta coincide con un texto reservado."""
    for content in _user_texts(record):
        parts = (content, *(split_rag_prompt(content) or ()))
        if any(normalize_eval_text(part) in texts for part in parts):
            return True
        if ngrams and not ngrams.isdisjoint(v2._word_ngrams(content, n=13, stride=1)):
            return True
    return False


def match_key(text: str) -> str:
    """Minúsculas, sin tildes ni puntuación."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (
        " " if unicodedata.category(c).startswith("P") else c
        for c in decomposed
        if unicodedata.category(c) not in ("Mn", "Cf")
    )
    return " ".join("".join(kept).split())


def _with_question(text: str) -> tuple[str, ...]:
    parts = split_rag_prompt(text)
    return (text, parts[1]) if parts else (text,)


def user_keys(record: dict[str, Any]) -> set[str]:
    """Cada turno de usuario completo y, si trae contexto, su pregunta."""
    texts = (part for content in _user_texts(record) for part in _with_question(content))
    return {key for text in texts if (key := match_key(text))}


def _blind_ngrams(text: str) -> set[tuple[str, ...]]:
    words = match_key(text).split()
    return {tuple(words[i : i + BLIND_NGRAM]) for i in range(len(words) - BLIND_NGRAM + 1)}


def build_blind_index(suite: dict[str, Any]) -> tuple[set[str], set[tuple[str, ...]]]:
    """`(textos, n-gramas)` de la suite. Las respuestas solo cuentan para los n-gramas."""
    texts: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for item in suite["items"]:
        for field, value in item.items():
            strings: list[str] = []
            _collect_strings({field: value}, strings)
            for text in strings:
                ngrams.update(_blind_ngrams(text))
                if field not in BLIND_ANSWER_KEYS:
                    texts.update(match_key(part) for part in _with_question(text))
    texts.discard("")
    return texts, ngrams


def matches_blind(
    record: dict[str, Any], texts: set[str], ngrams: set[tuple[str, ...]]
) -> bool:
    """Turno de usuario idéntico, u 8 palabras seguidas en un mensaje que no sea `system`."""
    if not texts.isdisjoint(user_keys(record)):
        return True
    return any(
        not ngrams.isdisjoint(_blind_ngrams(str(m["content"])))
        for m in record["messages"]
        if m["role"] != "system"
    )


def select_conversations(
    rows: Iterable[dict[str, Any]],
    tokenizer: CIRYNTokenizer,
    *,
    targets: dict[str, int],
    accept: Callable[[dict[str, Any]], bool],
    rng: random.Random,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    """Primero las OASST2 de 2+ turnos y completa con turno único, sin repetir ni duplicar."""
    multi: dict[str, list[dict[str, Any]]] = {lang: [] for lang in targets}
    single: dict[str, list[dict[str, Any]]] = {lang: [] for lang in targets}
    seen: set[str] = set()
    for row in rows:
        language = str(row["language"])
        if row["source"] == "ciryn_identity_curated" or language not in targets:
            continue
        lengths = [
            len(tokenizer.encode(m["content"]))
            for m in row["messages"]
            if m["role"] == "assistant"
        ]
        is_multi = len(lengths) > 1
        limit = MAX_MULTI_TOKENS if is_multi else MAX_SINGLE_TOKENS
        if not lengths or max(lengths) > limit or (is_multi and row["source"] != "oasst2"):
            continue
        key = v2._norm_user_hash(row["messages"])
        if key in seen or not accept(row):
            continue
        encoded = encode_chat_example(row["messages"], tokenizer, max_seq_len=max_seq_len)
        if encoded is None or encoded.turns_kept != len(lengths):
            continue
        seen.add(key)
        record = {**row, "id": f"v1_{key[:16]}"}
        record["category"] = "conv_multi_turn" if is_multi else "conv_general"
        (multi if is_multi else single)[language].append(record)

    chosen: list[dict[str, Any]] = []
    for language, target in targets.items():
        rng.shuffle(multi[language])
        rng.shuffle(single[language])
        pool = (multi[language] + single[language])[:target]
        if len(pool) < target:
            raise RuntimeError(f"Solo hay {len(pool)} de {target} conversaciones en {language}.")
        chosen.extend(pool)
    return chosen


def pretrain_texts(
    tokenized_dir: Path, tokenizer: CIRYNTokenizer
) -> Iterable[str]:
    """Documentos de `val`/`test` del preentrenamiento; falla si falta algún `.bin`."""
    paths = [tokenized_dir / f"{split}.bin" for split in PRETRAIN_SPLITS]
    if missing := [path.name for path in paths if not path.is_file()]:
        raise FileNotFoundError(f"Faltan en {tokenized_dir}: {', '.join(missing)}")
    eos = tokenizer.eos_id

    def documents() -> Iterable[str]:
        for path in paths:
            ids = np.fromfile(path, dtype=np.uint16)
            start = 0
            for end in [*np.flatnonzero(ids == eos).tolist(), len(ids)]:
                if end > start:
                    yield tokenizer.decode(ids[start:end].tolist())
                start = end + 1

    return documents()


def pretrain_overlaps(
    records: list[dict[str, Any]], documents: Iterable[str]
) -> list[bool]:
    """Por ejemplo, si un mensaje que no sea `system` comparte 13 palabras con `documents`."""
    grams = [
        {
            gram
            for m in record["messages"]
            if m["role"] != "system"
            for gram in v2._word_ngrams(str(m["content"]), n=13, stride=1)
        }
        for record in records
    ]
    # Se indexan los ejemplos y no los `.bin`, que no caben como n-gramas en memoria.
    wanted = set().union(*grams)
    found: set[tuple[str, ...]] = set()
    for text in documents:
        words = normalize_eval_text(text).split()
        found.update(wanted.intersection(zip(*(words[i:] for i in range(13)), strict=False)))
    return [not found.isdisjoint(g) for g in grams]


def strip_bom(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        for message in row["messages"]:
            message["content"] = message["content"].replace("\ufeff", "")
    return rows


def update_identity(records: Iterable[dict[str, Any]]) -> None:
    """Cambia la respuesta de las fichas de `IDENTITY_REPLIES`; falla si falta alguna."""
    found: set[str] = set()
    for record in records:
        messages = record["messages"]
        for message, reply in zip(messages, messages[1:], strict=False):
            if message["role"] == "user" and message["content"] in IDENTITY_REPLIES:
                reply["content"] = IDENTITY_REPLIES[message["content"]]
                found.add(message["content"])
    if missing := IDENTITY_REPLIES.keys() - found:
        raise RuntimeError(f"Fichas de identidad no encontradas: {sorted(missing)}")


def stale_identity(records: Iterable[dict[str, Any]]) -> int:
    """Mensajes que todavía juntan "CIRYN-1" con las cifras del modelo anterior."""
    return sum(
        "10.6" in str(m["content"]) and "CIRYN-1" in str(m["content"])
        for r in records
        for m in r["messages"]
    )


def curated_repeats(category: str, identity_repeat_factor: int) -> int:
    """`identity` usa el factor exacto del YAML; el resto, el perfil `polish` con tope 4."""
    if category == "identity":
        return identity_repeat_count(category, identity_repeat_factor, polish=False)
    count = identity_repeat_count(category, identity_repeat_factor, polish=True)
    return min(count, 4) if category in ("multi_turn", "context_memory") else count


def build_curated(
    identity: list[dict[str, Any]],
    abstention: list[dict[str, Any]],
    basics: list[dict[str, Any]],
    identity_repeat_factor: int,
) -> list[dict[str, Any]]:
    """Fichas curadas con las repeticiones del perfil `polish` de `prepare_sft_v2.py`."""
    rows: list[dict[str, Any]] = []
    for rec in identity:
        repeats = curated_repeats(str(rec.get("category", "simple_qa")), identity_repeat_factor)
        rows.extend(copy.deepcopy(rec) for _ in range(repeats))

    open_added: Counter[str] = Counter()
    for rec in abstention:
        if rec.get("category") != "abstention_contextual":
            if open_added[str(rec["language"])] >= 45:
                continue
            open_added[str(rec["language"])] += 1
        rows.append(copy.deepcopy(rec))

    for rec in basics:
        category = str(rec.get("category", ""))
        item = copy.deepcopy(rec)
        if category == "extractive_synthetic":
            item["messages"][2]["content"] = _anchor_reply(
                str(item["messages"][2]["content"]), str(item["language"])
            )
        repeats = 3 if category in ("language_switch", "extractive_synthetic") else 1
        rows.extend(copy.deepcopy(item) for _ in range(repeats))
    return rows


def _anchor_reply(text: str, language: str) -> str:
    """Alinea el extractivo sintético a "Según el contexto:" / "Based on the context:"."""
    for old, new in (
        ("Según el contexto, ", "Según el contexto: "),
        ("Based on the context, ", "Based on the context: "),
        ("According to the context, ", "Based on the context: "),
    ):
        if text.startswith(old):
            return new + text[len(old) :]
    return ("Según el contexto: " if language == "es" else "Based on the context: ") + text


def build_base_reading(common: dict[str, Any]) -> list[dict[str, Any]]:
    """QA de `v2_c3`: mismos cupos, barajado y reservas de `val` que `--profile polish`."""
    sq_es_ans, sq_es_unans = v2._collect_squad_es_v2(ans_target=880, unans_target=300, **common)
    mlqa_es = v2._collect_mlqa_es(target=385, **common)
    xquad_es = v2._collect_xquad(language="es", target=285, **common)
    xquad_en = v2._collect_xquad(language="en", target=285, **common)
    sq_en_ans, sq_en_unans = v2._collect_squad_en_v2(ans_target=1065, unans_target=270, **common)

    rng = random.Random(BASE_SEED)
    for rows in (sq_es_ans, sq_es_unans, mlqa_es, xquad_es, sq_en_ans, sq_en_unans, xquad_en):
        rng.shuffle(rows)
    return (
        sq_es_ans[80:]
        + mlqa_es[35:]
        + xquad_es[35:]
        + sq_en_ans[115:]
        + xquad_en[35:]
        + sq_es_unans[50:]
        + sq_en_unans[50:]
    )


def pinned_load_dataset(path: str, name: str | None = None, **kwargs: Any) -> Any:
    """`load_dataset` con la `revision` exacta de cada fuente."""
    return load_dataset(path, name, revision=REVISIONS[path], **kwargs)


def _passages_from_rows(source: str, rows: Iterable[tuple[str, QA]]) -> list[Passage]:
    grouped: dict[str, list[QA]] = {}
    for context, qa in rows:
        grouped.setdefault(context, []).append(qa)
    return [Passage(source, context, tuple(qas)) for context, qas in grouped.items()]


def load_passages() -> dict[str, list[Passage]]:
    """Pasajes completos con todas sus preguntas, por fuente."""

    def squad_es() -> Iterable[tuple[str, QA]]:
        repo = "CarPeAs/squad-es-v2-1-filtrado"
        for doc in pinned_load_dataset(repo, split="train", streaming=True):
            for para in doc["paragraphs"]:
                for qa in para["qas"]:
                    # Sin respuesta anotada pero no marcada imposible: no es un "no sé".
                    if not qa.get("is_impossible") and not qa.get("answers"):
                        continue
                    answers = [] if qa.get("is_impossible") else qa.get("answers") or []
                    yield (
                        str(para["context"]),
                        QA(
                            str(qa["id"]),
                            str(qa["question"]),
                            str(answers[0]["text"]) if answers else None,
                            int(answers[0].get("answer_start", -1)) if answers else -1,
                        ),
                    )

    def flat(repo: str, name: str | None, split: str) -> Iterable[tuple[str, QA]]:
        for row in pinned_load_dataset(repo, name, split=split, streaming=True):
            answers = row.get("answers") or {}
            texts = answers.get("text") or row.get("answers.text") or []
            starts = answers.get("answer_start") or row.get("answers.answer_start") or []
            yield (
                str(row["context"]),
                QA(
                    str(row["id"]),
                    str(row["question"]),
                    str(texts[0]) if texts else None,
                    int(starts[0]) if starts else -1,
                ),
            )

    return {
        "squad_es_v2": _passages_from_rows("squad_es_v2", squad_es()),
        "squad_v2_en": _passages_from_rows(
            "squad_v2_en", flat("rajpurkar/squad_v2", None, "train")
        ),
        "mlqa_es": _passages_from_rows(
            "mlqa_es", flat("AdaMLLab/mlqa_repaired", "mlqa.es.es", "test")
        ),
        "xquad_es": _passages_from_rows(
            "xquad_es", flat("google/xquad", "xquad.es", "validation")
        ),
        "xquad_en": _passages_from_rows(
            "xquad_en", flat("google/xquad", "xquad.en", "validation")
        ),
    }


def _question_key(question: str) -> str:
    return normalize_eval_text(mask_pii(_clean(question))[0])


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_language = Counter(str(r["language"]) for r in rows)
    by_source = Counter(f"{r['source']}|{r['language']}" for r in rows)
    by_category = Counter(f"{r.get('category', 'conv_general')}|{r['language']}" for r in rows)
    return {
        "examples": len(rows),
        "by_language": dict(sorted(by_language.items())),
        "by_source_lang": dict(sorted(by_source.items())),
        "by_category_lang": dict(sorted(by_category.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye `data/sft/v3` (Fase 20, Act. 20.2).")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/base_50m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_base_50m_v3.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-20-SFT-DATA-001")
    parser.add_argument(
        "--blind-suite", type=Path, help="Suite ciega privada (solo la corre su custodio)."
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.sft is not None
    sft = cfg.sft
    blind = None
    if args.blind_suite:
        blind = build_blind_index(
            load_sealed_blind_suite(args.blind_suite, seal_metadata_path=repo / BLIND_SEAL)
        )
    logger = configure_logging(
        name="ciryn.prepare_sft_v3", log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl"
    )
    tokenizer_dir = (repo / sft.tokenizer_dir).resolve()
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir, verify_checksum=True)
    v1_dir = repo / "data" / "sft" / "v1"
    out_dir = (repo / sft.sft_data_dir).resolve()
    if compute_file_sha256(v1_dir / "train.jsonl") != V1_TRAIN_SHA256:
        raise RuntimeError("data/sft/v1/train.jsonl no coincide con EXP-08-SFT-DATA-001.")
    v2.load_dataset = pinned_load_dataset

    # 1. Textos reservados: suites de evaluación y todo `val`/`test` SFT en disco.
    factual_path = repo / "configs" / "eval" / "factual_rag_eval_v1.yaml"
    chat_path = repo / sft.chat_eval_config
    eval_texts: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for item in yaml.safe_load(chat_path.read_text(encoding="utf-8"))["prompts"]:
        for text in _user_texts(item):
            eval_texts.add(normalize_eval_text(text))
            ngrams.update(v2._word_ngrams(text, n=13, stride=1))
    for item in yaml.safe_load(factual_path.read_text(encoding="utf-8"))["prompts"]:
        eval_texts.add(normalize_eval_text(str(item["question"])))
        if item.get("context"):
            eval_texts.add(normalize_eval_text(str(item["context"])))
            ngrams.update(v2._word_ngrams(str(item["context"]), n=13, stride=1))

    heldout_files = sorted(
        path
        for name in ("val_es.jsonl", "val_en.jsonl", "test.jsonl")
        for path in (repo / "data" / "sft").glob(f"*/{name}")
        if path.parent != out_dir
    )
    heldout = [r for path in heldout_files for r in v2._load_jsonl(path)]
    repeat_rows = [
        r for path in heldout_files if path.parent.name in ("v1", "v1_stage2")
        for r in v2._load_jsonl(path)
    ]
    repeat_keys = {key for r in repeat_rows for key in user_keys(r)}
    if not repeat_rows:
        raise RuntimeError("No hay val/test de data/sft/v1 ni data/sft/v1_stage2.")
    pretrain_docs = pretrain_texts(repo / PRETRAIN_DIR, tokenizer)
    heldout_hashes = {v2._norm_user_hash(r["messages"]) for r in heldout}
    reserved_texts = eval_texts | {normalize_eval_text(t) for r in heldout for t in _user_texts(r)}

    def accept_train(record: dict[str, Any]) -> bool:
        return v2._norm_user_hash(record["messages"]) not in heldout_hashes and not is_blocked(
            record, reserved_texts, ngrams
        )

    # 2. Base de `v2_c3`, conversación de `v1` y fichas curadas.
    logger.info("Reconstruyendo la base de lectura de v2_c3...")
    system_prompts = {"es": sft.system_prompt_es, "en": sft.system_prompt_en}
    base_reading = build_base_reading(
        {
            "sys_es": sft.system_prompt_es,
            "sys_en": sft.system_prompt_en,
            "tokenizer": tokenizer,
            "blocked_texts": reserved_texts,
            "blocked_ngrams": ngrams,
            "max_seq_len": sft.seq_len,
            "max_supervised_tokens": MAX_SUPERVISED_TOKENS,
            "polish_mode": True,
        }
    )
    rng = random.Random(SEED)
    v1_train = strip_bom(v2._load_jsonl(v1_dir / "train.jsonl"))
    conversations = select_conversations(
        v1_train,
        tokenizer,
        targets=CONVERSATION_TARGETS,
        accept=accept_train,
        rng=rng,
        max_seq_len=sft.seq_len,
    )
    identity = {
        v2._norm_user_hash(r["messages"]): r
        for r in v1_train
        if r["source"] == "ciryn_identity_curated"
    }
    update_identity(identity.values())
    curated_paths = [
        repo / "data_curated" / "ciryn_abstention_es_en.jsonl",
        repo / "data_curated" / "ciryn_basics_and_switch_es_en.jsonl",
    ]
    curated_all = build_curated(
        list(identity.values()),
        strip_bom(v2._load_jsonl(curated_paths[0])),
        strip_bom(v2._load_jsonl(curated_paths[1])),
        sft.identity_repeat_factor,
    )
    curated = [r for r in curated_all if accept_train(r)]
    for record in strip_bom(base_reading):
        encoded = encode_chat_example(record["messages"], tokenizer, max_seq_len=sft.seq_len)
        assert encoded is not None
        record["total_tokens"] = len(encoded.input_ids)
        record["supervised_tokens"] = encoded.num_supervised_tokens
    fixed = conversations + curated + base_reading

    # 3. Pasajes completos; los que usó la base (en cualquier idioma) no sirven para `val`.
    logger.info("Cargando pasajes completos...")
    passages = load_passages()
    for source_passages in passages.values():
        rng.shuffle(source_passages)
    base_questions = {normalize_eval_text(q) for _, q in _rag_parts(base_reading)}
    used_ids: set[str] = set()
    matched: set[str] = set()
    for source_passages in passages.values():
        for passage in source_passages:
            hits = base_questions.intersection(_question_key(qa.question) for qa in passage.qas)
            if hits:
                matched |= hits
                used_ids |= passage.ids
    if base_questions - matched:
        raise RuntimeError(f"{len(base_questions - matched)} preguntas base sin pasaje.")

    fixed_keys = {k for context, _ in _rag_parts(fixed) for k in context_keys(context)}
    used_questions = set(base_questions)
    val_ids: set[str] = set()

    def build(passage: Passage, qa: QA, position: str | None, index: int) -> dict[str, Any] | None:
        return build_reading_record(
            passage,
            qa,
            position=position,
            index=index,
            rng=rng,
            tokenizer=tokenizer,
            system_prompts=system_prompts,
            max_seq_len=sft.seq_len,
        )

    def take_question(record: dict[str, Any]) -> None:
        used_questions.update(normalize_eval_text(q) for _, q in _rag_parts([record]))

    def is_new_question(record: dict[str, Any]) -> bool:
        return all(normalize_eval_text(q) not in used_questions for _, q in _rag_parts([record]))

    def accept_val(passage: Passage, record: dict[str, Any]) -> bool:
        ok = (
            used_ids.isdisjoint(passage.ids)
            and is_new_question(record)
            and fixed_keys.isdisjoint(context_keys(passage.context))
            and not is_blocked(record, eval_texts, ngrams)
        )
        if ok:
            val_ids.update(passage.ids)
            take_question(record)
        return ok

    def read(
        quotas: dict[str, int],
        answerable: bool,
        accept: Callable[[Passage, dict[str, Any]], bool],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        done: Counter[str] = Counter()
        for source, quota in quotas.items():
            language = SOURCE_LANGUAGE[source]
            rows += select_reading(
                passages[source],
                quota=quota,
                answerable=answerable,
                build=build,
                accept=accept,
                offset=done[language],
            )
            done[language] += quota
        return rows

    # 4. `val_sft_dev` primero; después la lectura nueva de `train`, sin sus pasajes.
    val_reading = read(VAL_ANSWERABLE, True, accept_val) + read(
        VAL_UNANSWERABLE, False, accept_val
    )
    val_keys = keys_of_passages(passages, val_ids)
    new_ids: set[str] = set()

    def accept_new(passage: Passage, record: dict[str, Any]) -> bool:
        contexts = [context for context, _ in _rag_parts([record])]
        ok = (
            val_ids.isdisjoint(passage.ids)
            and is_new_question(record)
            and all(val_keys.isdisjoint(context_keys(c)) for c in contexts)
            and accept_train(record)
        )
        if ok:
            new_ids.update(passage.ids)
            take_question(record)
        return ok

    new_reading = read(TRAIN_ANSWERABLE, True, accept_new) + read(
        TRAIN_UNANSWERABLE, False, accept_new
    )
    val_conversations: list[dict[str, Any]] = []
    for language, target in VAL_CONVERSATION_TARGETS.items():
        val_conversations += select_conversations(
            strip_bom(v2._load_jsonl(v1_dir / f"val_{language}.jsonl")),
            tokenizer,
            targets={language: target},
            accept=lambda r: not is_blocked(r, eval_texts, ngrams),
            rng=rng,
            max_seq_len=sft.seq_len,
        )

    train = fixed + new_reading
    rng.shuffle(train)
    val = {
        lang: [r for r in val_conversations + val_reading if r["language"] == lang]
        for lang in ("es", "en")
    }
    for rows in val.values():
        rng.shuffle(rows)
    val_all = val["es"] + val["en"]

    # Retiradas sin reponer, después de todo el azar para que `val` no cambie.
    logger.info("Cruzando con val/test del preentrenamiento...")
    overlaps = pretrain_overlaps(train + val_all, pretrain_docs)
    if val_hits := sum(overlaps[len(train) :]):
        raise RuntimeError(
            f"{val_hits} ejemplos de val_sft_dev coinciden con el preentrenamiento; "
            "no se escribió nada."
        )
    removed_by_pretrain = sum(overlaps[: len(train)])
    train = [r for r, hit in zip(train, overlaps, strict=False) if not hit]
    size = len(train)
    train = [r for r in train if repeat_keys.isdisjoint(user_keys(r))]
    removed_by_heldout = size - len(train)
    blind_report: str | dict[str, int] = "pendiente del custodio"
    if blind:
        val_hits = sum(matches_blind(r, *blind) for r in val_all)
        if val_hits:
            raise RuntimeError(
                f"{val_hits} ejemplos de val coinciden con la suite ciega; no se escribió nada."
            )
        size = len(train)
        train = [r for r in train if not matches_blind(r, *blind)]
        blind_report = {
            "retirados": size - len(train),
            "coincidencias_restantes": sum(matches_blind(r, *blind) for r in train + val_all),
        }
    val_user_keys = {key for r in val_all for key in user_keys(r)}
    size = len(train)
    train = [r for r in train if val_user_keys.isdisjoint(user_keys(r))]
    removed_by_val = size - len(train)

    # 5. Verificación final: cero fuga y todo cabe entero en la ventana.
    train_parts = _rag_parts(train)
    val_parts = _rag_parts(val_all)
    leaks = {
        "train_vs_reservados": sum(not accept_train(r) for r in train),
        "train_vs_val_conversacion": len(
            {v2._norm_user_hash(r["messages"]) for r in train}
            & {v2._norm_user_hash(r["messages"]) for r in val_all}
        ),
        "train_vs_val_pasajes": len(
            {k for c, _ in train_parts for k in context_keys(c)}
            & {k for c, _ in val_parts for k in context_keys(c)}
        ),
        "train_vs_val_pasajes_por_id_es_en": len((used_ids | new_ids) & val_ids),
        "train_vs_val_mensajes_usuario": sum(
            not val_user_keys.isdisjoint(user_keys(r)) for r in train
        ),
        "train_vs_val_preguntas": len(
            {normalize_eval_text(q) for _, q in train_parts}
            & {normalize_eval_text(q) for _, q in val_parts}
        ),
    }
    truncated = sum(
        (enc := encode_chat_example(r["messages"], tokenizer, max_seq_len=sft.seq_len)) is None
        or enc.turns_kept != sum(m["role"] == "assistant" for m in r["messages"])
        for r in train + val_all
    )
    leaks["train_vs_preentrenamiento"] = sum(
        pretrain_overlaps(train, pretrain_texts(repo / PRETRAIN_DIR, tokenizer))
    )
    leaks["train_vs_preguntas_heldout_v1"] = sum(
        not repeat_keys.isdisjoint(user_keys(r)) for r in train
    )
    if stale := stale_identity(train):
        raise RuntimeError(f'{stale} mensajes de train juntan "10.6" y "CIRYN-1".')
    if any(leaks.values()) or truncated:
        raise RuntimeError(f"Verificación fallida: fugas={leaks} truncados={truncated}")

    checksums = {
        "train.jsonl": v2._write_jsonl(out_dir / "train.jsonl", train),
        "val_es.jsonl": v2._write_jsonl(out_dir / "val_es.jsonl", val["es"]),
        "val_en.jsonl": v2._write_jsonl(out_dir / "val_en.jsonl", val["en"]),
    }
    train_counts = _counts(train)
    reading_stats: dict[str, Any] = {}
    if blind:
        # Sin desgloses por fuente ni categoría: al restarlos dirían qué se retiró.
        train_counts = {key: train_counts[key] for key in ("examples", "by_language")}
    else:
        reading = [r for r in train + val_all if "passage_id" in r]
        reading_stats = {
            "answer_position": dict(
                sorted(
                    Counter(
                        str(r["answer_position"]) for r in reading if r["answer_position"]
                    ).items()
                )
            ),
            "sentences_per_passage": dict(
                sorted(Counter(str(r["sentences"]) for r in reading).items())
            ),
        }
    dirty = get_git_dirty_files(repo)
    # Solo conteos, semillas, revisiones y SHA-256: nunca textos de los ejemplos.
    manifest = {
        "experiment_id": args.experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "git_commit": get_git_commit(repo),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "seed": SEED,
        "base_seed": BASE_SEED,
        "identity_repeat_factor": sft.identity_repeat_factor,
        "dataset_revisions": REVISIONS,
        "input_sha256": {
            path.relative_to(repo).as_posix(): compute_file_sha256(path)
            for path in (
                Path(__file__).resolve(),
                repo / "scripts" / "prepare_sft_v2.py",
                repo / args.config,
                tokenizer_dir / "tokenizer.json",
                v1_dir / "train.jsonl",
                chat_path,
                factual_path,
                *curated_paths,
                *heldout_files,
                *([repo / BLIND_SEAL] if blind else []),
            )
        },
        "splits": {
            "train": {
                **train_counts,
                "total_tokens": sum(
                    len(e.input_ids)
                    for r in train
                    if (e := encode_chat_example(r["messages"], tokenizer, max_seq_len=sft.seq_len))
                ),
            },
            "val_es": _counts(val["es"]),
            "val_en": _counts(val["en"]),
        },
        "new_reading_train_and_val": reading_stats,
        "curated_skipped_by_overlap": len(curated_all) - len(curated),
        "removed_user_message_in_val": removed_by_val,
        "removed_pretrain_overlap": removed_by_pretrain,
        "removed_question_in_sft_v1_heldout": removed_by_heldout,
        "leaks_verified": leaks,
        "blind_eval_overlap": blind_report,
        "checksums_sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
