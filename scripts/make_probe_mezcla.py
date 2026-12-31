"""Construye `data/sft/probe_mezcla` para `EXP-20-SFT-PROBE-MEZCLA` (Fase 20).

Parte de `data/sft/v3_1/train.jsonl`, conserva conversación y diálogo curado, reemplaza la
lectura por pasajes reales de 2–6 oraciones (`extractive_multi`, balanceados inicio/medio/final),
reemplaza la abstención con contexto por 2/3 difícil (`abstention_multi` + `abstention_removed`)
y 1/3 aleatoria (`abstention_random`) en 2–6 oraciones, y ajusta `identity` (×5) y
`language_switch` (×2). Copia `val_es.jsonl` y `val_en.jsonl` byte a byte sin tocar `v3_1`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

import make_probe_orden as probe_orden  # noqa: E402
import prepare_sft_v3 as v3  # noqa: E402
import prepare_sft_v3_1 as v31  # noqa: E402
from ciryn.config import load_project_config  # noqa: E402
from ciryn.data.language import detect_document_language  # noqa: E402
from ciryn.data.pii import mask_pii  # noqa: E402
from ciryn.data.sft_dataset import encode_chat_example  # noqa: E402
from ciryn.inference.chat_manager import format_rag_context_prompt  # noqa: E402
from ciryn.tokenizer import CIRYNTokenizer  # noqa: E402
from ciryn.training import compute_file_sha256  # noqa: E402
from ciryn.training.tracker import get_git_commit, get_git_dirty_files  # noqa: E402

SEED = 2006
EXPERIMENT_ID = "EXP-20-SFT-PROBE-MEZCLA"
SOURCE_DIR = Path("data/sft/v3_1")
IDENTITY_REPEATS = 5
LANG_SWITCH_REPEATS = 2
SEQ_LEN = 1024

CONV_CATEGORIES = frozenset(
    {
        "conv_general",
        "conv_multi_turn",
        "simple_qa",
        "context_memory",
        "multi_turn",
        "simple_instructions",
        "ambiguous",
        "nonsense",
    }
)
OTHER_CATEGORIES = frozenset({"identity", "language_switch", "basic_facts", "abstention_open"})
READING_CATEGORIES = frozenset({"extractive_multi"})
ABST_CATEGORIES = frozenset({"abstention_multi", "abstention_removed", "abstention_random"})

# Cupos finales exactos (total = 9,392; ES = 5,008 / EN = 4,384, idéntico a v3_1).
READING_TOTAL = {"es": 1800, "en": 1560}
ABST_MULTI_TOTAL = {"es": 361, "en": 311}
ABST_REMOVED_TOTAL = {"es": 361, "en": 311}
ABST_RANDOM_TOTAL = {"es": 360, "en": 312}

# Cupos máximos por fuente secundaria (el resto se completa con SQuAD-ES / SQuAD-EN).
READING_SOURCE_CAPS: dict[str, list[tuple[str, int | None]]] = {
    "es": [("xquad_es", 60), ("mlqa_es", 400), ("squad_es_v2", None)],
    "en": [("xquad_en", 60), ("squad_v2_en", None)],
}
REMOVED_SOURCE_CAPS: dict[str, list[tuple[str, int | None]]] = {
    "es": [("xquad_es", 20), ("mlqa_es", 100), ("squad_es_v2", None)],
    "en": [("xquad_en", 20), ("squad_v2_en", None)],
}
RANDOM_SOURCES = {"es": ("mlqa_es", "squad_es_v2"), "en": ("squad_v2_en",)}

SW_BUCKETS = ("1", "2", "3", "4+")
DIGIT_RE = re.compile(r"\d+")
MIN_REMOVED_SENT_CHARS = 25
REMOVED_ABBR_END_RE = re.compile(r"\b(?:v|etc|sr|dr|st|no)\.$", re.IGNORECASE)


def word_stem(word: str) -> str:
    """Primeros 5 caracteres (ya normalizados con `match_key`); <=4 letras, exactas."""
    return word[:5] if len(word) >= 5 else word


def content_stems(text: str) -> set[str]:
    return {word_stem(w) for w in v31.content_words(text)}


def has_bad_removed_sentence(sentences: list[str]) -> tuple[bool, bool]:
    """Devuelve `(has_short, has_abbr)` para las oraciones de `abstention_removed`."""
    has_short = any(len(s.strip()) < MIN_REMOVED_SENT_CHARS for s in sentences)
    has_abbr = any(bool(REMOVED_ABBR_END_RE.search(s.strip())) for s in sentences)
    return has_short, has_abbr


def sw_bucket(sw: int) -> str:
    if sw <= 0:
        return "0"
    return "4+" if sw >= 4 else str(sw)


def shared_word_count(context: str, question: str) -> int:
    return len(v31.content_words(context) & v31.content_words(question))


def line_aware_sentence_count(context: str) -> int:
    total = 0
    for line in context.splitlines():
        line = line.strip()
        if line:
            total += len(v3.split_sentences(line))
    return total


def record_grams(record: dict[str, Any]) -> set[tuple[str, ...]]:
    return {
        gram
        for m in record["messages"]
        if m["role"] != "system"
        for gram in v3.v2._word_ngrams(v3.match_key(str(m["content"])), n=13, stride=1)
    }


def repeat_category(
    records: list[dict[str, Any]], category: str, factor: int
) -> list[dict[str, Any]]:
    """Cada ficha única de `category` (por `id`) queda repetida exactamente `factor` veces."""
    cards: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec["category"] == category and rec["id"] not in cards:
            cards[rec["id"]] = rec
    return [copy.deepcopy(card) for card in cards.values() for _ in range(factor)]


def load_reserved(repo: Path, out_dir: Path) -> dict[str, Any]:
    """Carga todos los textos reservados de `val_sft_dev`, `v1`/`v1_stage2` y evaluaciones."""
    heldout_files = sorted(
        p
        for name in ("val_es.jsonl", "val_en.jsonl", "test.jsonl")
        for p in (repo / "data/sft").glob(f"*/{name}")
        if p.parent.resolve() != out_dir
    )
    for version in ("v1", "v1_stage2", "v3_1"):
        if not any(p.parent.name == version for p in heldout_files):
            raise RuntimeError(f"Faltan datos reservados de data/sft/{version}.")

    heldout = [
        json.loads(line)
        for p in heldout_files
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reserved_parts = v3._rag_parts(heldout)
    reserved_texts = {v3.match_key(t) for r in heldout for t in v3._user_texts(r)}
    reserved_sentences = {k for c, _ in reserved_parts for k in v3.context_keys(c)}
    reserved_questions = {v3.match_key(q) for _, q in reserved_parts}
    reserved_ids = {str(r["passage_id"]) for r in heldout if r.get("passage_id")}
    reserved_grams = {g for r in heldout for g in record_grams(r)}

    # También reserva los ids excluidos manualmente en v3_1.
    excluded_rows_path = repo / v31.EXCLUDED_ROWS
    if excluded_rows_path.is_file():
        for line in excluded_rows_path.read_text(encoding="utf-8").splitlines():
            row_id = line.strip()
            if row_id and not row_id.startswith("#"):
                reserved_ids.add(row_id.rsplit("_", 1)[-1])

    def reserve_text(text: str) -> None:
        key = v3.match_key(text)
        if key:
            reserved_texts.add(key)
            reserved_grams.update(v3.v2._word_ngrams(key, n=13, stride=1))

    for r in heldout:
        for m in r["messages"]:
            if m["role"] == "user":
                reserve_text(str(m["content"]))
    for r_context, r_question in reserved_parts:
        reserve_text(r_context)
        reserve_text(r_question)

    chat = yaml.safe_load((repo / "configs/eval/chat_eval_v1.yaml").read_text(encoding="utf-8"))
    factual = yaml.safe_load(
        (repo / "configs/eval/factual_rag_eval_v1.yaml").read_text(encoding="utf-8")
    )
    for item in chat["prompts"]:
        for text in v3._user_texts(item):
            reserve_text(text)
    for item in factual["prompts"]:
        q = str(item["question"])
        reserved_questions.add(v3.match_key(q))
        reserve_text(q)
        if item.get("context"):
            c = str(item["context"])
            reserve_text(c)
            reserved_sentences.update(v3.context_keys(c))

    return {
        "heldout_files": heldout_files,
        "heldout": heldout,
        "texts": reserved_texts,
        "sentences": reserved_sentences,
        "questions": reserved_questions,
        "ids": reserved_ids,
        "grams": reserved_grams,
    }


def is_leaked(record: dict[str, Any], reserved: dict[str, Any]) -> bool:
    parts = v3._rag_parts([record])
    texts = [t for c, q in parts for t in (c, q)] + v3._user_texts(record)
    return (
        any(v3.match_key(t) in reserved["texts"] for t in texts)
        or any(v3.match_key(q) in reserved["questions"] for _, q in parts)
        or any(not reserved["sentences"].isdisjoint(v3.context_keys(c)) for c, _ in parts)
        or not reserved["grams"].isdisjoint(record_grams(record))
    )


def make_abstention_record(
    *,
    record_id: str,
    source: str,
    license_name: str,
    language: str,
    category: str,
    passage_id: str,
    context: str,
    question: str,
    system_prompt: str,
    tokenizer: CIRYNTokenizer,
) -> dict[str, Any] | None:
    """Arma y valida una ficha de abstención con contexto (2–6 oraciones, <= SEQ_LEN)."""
    n_sents = line_aware_sentence_count(context)
    if not (v3.MIN_SENTENCES <= n_sents <= v3.MAX_SENTENCES):
        return None
    if not (v3.MIN_SENTENCES <= len(v3.split_sentences(context)) <= v3.MAX_SENTENCES):
        return None
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": format_rag_context_prompt(question, context, language=language),
        },
        {"role": "assistant", "content": v31.REFUSALS[language]},
    ]
    encoded = encode_chat_example(
        messages, tokenizer, max_seq_len=SEQ_LEN, language=language, source=source
    )
    if (
        encoded is None
        or encoded.turns_kept != 1
        or encoded.num_supervised_tokens > v3.MAX_SUPERVISED_TOKENS
    ):
        return None
    return {
        "id": record_id,
        "source": source,
        "license": license_name,
        "language": language,
        "category": category,
        "passage_id": passage_id,
        "sentences": n_sents,
        "answer_position": None,
        "shared_words": shared_word_count(context, question),
        "messages": messages,
        "total_tokens": len(encoded.input_ids),
        "supervised_tokens": encoded.num_supervised_tokens,
    }


def build_abstention_multi_candidate(
    passage: v3.Passage,
    qa: v3.QA,
    *,
    rng: random.Random,
    tokenizer: CIRYNTokenizer,
    system_prompts: dict[str, str],
) -> dict[str, Any] | None:
    """Ventana de 2–6 oraciones centrada en la oración con mayor solapamiento léxico."""
    lang = v3.SOURCE_LANGUAGE[passage.source]
    question = v3._clean(qa.question)
    if not 10 <= len(question) <= 260:
        return None
    spans = v3.split_sentences(passage.context)
    sentences = [v3._clean(passage.context[a:b]) for a, b in spans]
    if len(sentences) < v3.MIN_SENTENCES:
        return None

    q_cw = v31.content_words(question)
    scores = [len(v31.content_words(s) & q_cw) for s in sentences]
    best_score = max(scores)
    best_idxs = [i for i, sc in enumerate(scores) if sc == best_score]
    anchor = rng.choice(best_idxs)
    window = v3.pick_window(len(sentences), anchor, None, rng)
    if window is None:
        return None

    context, pii_c = mask_pii(" ".join(sentences[window[0] : window[1]]))
    question, pii_q = mask_pii(question)
    if sum(pii_c.values()) + sum(pii_q.values()) > 3:
        return None
    detected, score = detect_document_language(context, snippet_chars=300)
    if detected != lang or score < 0.75:
        return None
    if shared_word_count(context, question) < 1:
        return None

    return make_abstention_record(
        record_id=f"probe_mezcla_am_{passage.source}_{qa.qid}",
        source=passage.source,
        license_name=v3.LICENSES[passage.source],
        language=lang,
        category="abstention_multi",
        passage_id=min(passage.ids),
        context=context,
        question=question,
        system_prompt=system_prompts[lang],
        tokenizer=tokenizer,
    )


def build_abstention_removed_candidate(
    passage: v3.Passage,
    qa: v3.QA,
    *,
    rng: random.Random,
    tokenizer: CIRYNTokenizer,
    system_prompts: dict[str, str],
    filter_stats: Counter[str],
) -> dict[str, Any] | None:
    """Toma un pasaje de 3+ oraciones con respuesta y quita la oración que la contiene."""
    lang = v3.SOURCE_LANGUAGE[passage.source]
    question = v3._clean(qa.question)
    if not 10 <= len(question) <= 260 or qa.answer is None:
        return None
    answer = v3._clean(qa.answer).strip(" .;,:")
    answer_key = v3.match_key(answer)
    if not (2 <= len(answer) <= 180) or len(answer_key) < 2:
        return None

    spans = v3.split_sentences(passage.context)
    sentences = [v3._clean(passage.context[a:b]) for a, b in spans]
    if len(sentences) < v3.MIN_SENTENCES + 1:
        return None

    hits = [i for i, s in enumerate(sentences) if answer.lower() in s.lower()]
    if len(hits) != 1:
        return None
    target = hits[0]
    if qa.answer_start >= 0 and not (spans[target][0] <= qa.answer_start < spans[target][1]):
        return None

    # Ventanas contiguas de 3–7 oraciones que incluyen `target` → quedan 2–6 al quitarla.
    q_cw = v31.content_words(question)
    ans_stems = content_stems(answer)
    ans_new_digits = set(DIGIT_RE.findall(answer)) - set(DIGIT_RE.findall(question))

    base_valid = 0
    passed_sent_filter = 0
    rejected_short = False
    rejected_abbr = False
    rejected_stem = False
    valid_windows: list[tuple[int, str]] = []
    max_win = min(v3.MAX_SENTENCES + 1, len(sentences))
    for size in range(v3.MIN_SENTENCES + 1, max_win + 1):
        for start in range(max(0, target - size + 1), min(target, len(sentences) - size) + 1):
            rest = sentences[start:target] + sentences[target + 1 : start + size]
            raw_ctx = " ".join(rest)
            raw_key = v3.match_key(raw_ctx)
            if answer.lower() in raw_ctx.lower() or answer_key in raw_key:
                continue
            if not ans_new_digits.isdisjoint(set(DIGIT_RE.findall(raw_ctx))):
                continue
            ctx_cw = v31.content_words(raw_ctx)
            sw = len(ctx_cw & q_cw)
            if sw < 1:
                continue

            base_valid += 1
            filter_stats["windows_base_valid"] += 1

            # Filtro 1: ninguna oración restante < 25 caracteres o terminada en abreviatura.
            has_short, has_abbr = has_bad_removed_sentence(rest)
            if has_short or has_abbr:
                filter_stats["windows_discarded_short_or_abbr"] += 1
                if has_short:
                    filter_stats["windows_discarded_short"] += 1
                    rejected_short = True
                if has_abbr:
                    filter_stats["windows_discarded_abbr"] += 1
                    rejected_abbr = True
                continue
            passed_sent_filter += 1

            # Filtro 2: ninguna palabra de contenido de la respuesta (por raíz) en el resto.
            ctx_stems = {word_stem(w) for w in ctx_cw}
            if not ans_stems.isdisjoint(ctx_stems):
                filter_stats["windows_discarded_answer_stem"] += 1
                rejected_stem = True
                continue

            valid_windows.append((sw, raw_ctx))

    if not valid_windows:
        if base_valid > 0:
            filter_stats["qa_base_valid"] += 1
            if passed_sent_filter == 0:
                filter_stats["qa_discarded_short_or_abbr"] += 1
                if rejected_short:
                    filter_stats["qa_discarded_short"] += 1
                if rejected_abbr:
                    filter_stats["qa_discarded_abbr"] += 1
            elif rejected_stem:
                filter_stats["qa_discarded_answer_stem"] += 1
        return None
    filter_stats["qa_base_valid"] += 1

    # Elige una ventana con el mayor solapamiento posible (rompiendo empates al azar).
    best_sw = max(sw for sw, _ in valid_windows)
    raw_ctx = rng.choice([ctx for sw, ctx in valid_windows if sw == best_sw])

    context, pii_c = mask_pii(raw_ctx)
    question, pii_q = mask_pii(question)
    if sum(pii_c.values()) + sum(pii_q.values()) > 3:
        return None
    if answer.lower() in context.lower() or answer_key in v3.match_key(context):
        return None
    final_sents = [context[a:b].strip() for a, b in v3.split_sentences(context)]
    if any(has_bad_removed_sentence(final_sents)):
        filter_stats["qa_discarded_short_or_abbr_post_pii"] += 1
        return None
    if not ans_stems.isdisjoint(content_stems(context)):
        filter_stats["qa_discarded_answer_stem_post_pii"] += 1
        return None
    detected, score = detect_document_language(context, snippet_chars=300)
    if detected != lang or score < 0.75:
        return None
    if shared_word_count(context, question) < 1:
        return None

    return make_abstention_record(
        record_id=f"probe_mezcla_rem_{passage.source}_{qa.qid}",
        source=passage.source,
        license_name=v3.LICENSES[passage.source],
        language=lang,
        category="abstention_removed",
        passage_id=min(passage.ids),
        context=context,
        question=question,
        system_prompt=system_prompts[lang],
        tokenizer=tokenizer,
    )


def select_matched_sw(
    pool: list[dict[str, Any]],
    target: int,
    target_bucket_ratios: dict[str, float],
    existing_buckets: Counter[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Selecciona `target` ejemplos procurando igualar la distribución de `shared_words`."""
    if len(pool) < target:
        raise RuntimeError(f"Pool insuficiente: {len(pool)} < {target}.")
    total_final = target + sum(existing_buckets.values())
    desired: dict[str, int] = {}
    for b in SW_BUCKETS:
        want = int(round(target_bucket_ratios.get(b, 0.0) * total_final)) - existing_buckets[b]
        desired[b] = max(0, want)

    # Ajusta suma de `desired` exactamente a `target`.
    diff = target - sum(desired.values())
    order_adj = sorted(SW_BUCKETS, key=lambda b: -target_bucket_ratios.get(b, 0.0))
    idx = 0
    while diff != 0:
        b = order_adj[idx % len(order_adj)]
        if diff > 0:
            desired[b] += 1
            diff -= 1
        elif desired[b] > 0:
            desired[b] -= 1
            diff += 1
        idx += 1

    by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in SW_BUCKETS}
    for rec in pool:
        b = sw_bucket(int(rec["shared_words"]))
        if b in by_bucket:
            by_bucket[b].append(rec)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for b in SW_BUCKETS:
        take = min(desired[b], len(by_bucket[b]))
        selected.extend(by_bucket[b][:take])
        leftovers.extend(by_bucket[b][take:])

    if len(selected) < target:
        # Si faltaron en buckets altos (3, 4+), rellena prefiriendo mayor shared_words.
        leftovers.sort(key=lambda r: (-int(r["shared_words"]), rng.random()))
        selected.extend(leftovers[: target - len(selected)])
    return selected


def sw_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sws = []
    for r in rows:
        parts = v3.split_rag_prompt(r["messages"][1]["content"])
        assert parts is not None
        sws.append(shared_word_count(parts[0], parts[1]))
    n = len(sws)
    counts = Counter(sw_bucket(x) for x in sws)
    ordered = {k: counts.get(k, 0) for k in ("0", "1", "2", "3", "4+")}
    return {
        "n": n,
        "mean": round(statistics.mean(sws), 3) if n else 0.0,
        "median": round(statistics.median(sws), 2) if n else 0.0,
        "buckets": ordered,
        "buckets_pct": {k: round(100.0 * v / n, 2) if n else 0.0 for k, v in ordered.items()},
    }


def group_of(category: str) -> str:
    if category in CONV_CATEGORIES:
        return "conversacion"
    if category in READING_CATEGORIES:
        return "lectura"
    if category in ABST_CATEGORIES:
        return "abstencion_con_contexto"
    if category in OTHER_CATEGORIES:
        return "otros"
    raise ValueError(f"Categoría desconocida: {category}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sft/sft_base_50m_probe_mezcla.yaml"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_project_config(
        REPO / "configs/base.yaml",
        override_paths=(REPO / "configs/model/base_50m.yaml", REPO / args.config),
        env_file=REPO / ".env",
    )
    assert cfg.sft is not None
    sft = cfg.sft
    source_dir = (REPO / SOURCE_DIR).resolve()
    out_dir = (REPO / sft.sft_data_dir).resolve()
    if out_dir == source_dir:
        raise RuntimeError(f"{SOURCE_DIR} no se puede sobrescribir.")

    # 1. Verifica integridad de data/sft/v3_1 (sin modificarlo).
    for name, expected in probe_orden.SHA256.items():
        actual = compute_file_sha256(source_dir / f"{name}.jsonl")
        if actual != expected:
            raise RuntimeError(f"SHA-256 inesperado en {source_dir / f'{name}.jsonl'}: {actual}")

    tokenizer_dir = (REPO / sft.tokenizer_dir).resolve()
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir, verify_checksum=True)
    system_prompts = {"es": sft.system_prompt_es, "en": sft.system_prompt_en}
    rng = random.Random(SEED)

    v31_train = v3.v2._load_jsonl(source_dir / "train.jsonl")
    val_es = v3.v2._load_jsonl(source_dir / "val_es.jsonl")
    val_en = v3.v2._load_jsonl(source_dir / "val_en.jsonl")
    val_dev = val_es + val_en

    # 2. Conserva conversación, diálogo curado, otros, extractive_multi y abstention_multi (sw>=1).
    kept_conv = [copy.deepcopy(r) for r in v31_train if r["category"] in CONV_CATEGORIES]
    kept_others = (
        repeat_category(v31_train, "identity", IDENTITY_REPEATS)
        + repeat_category(v31_train, "language_switch", LANG_SWITCH_REPEATS)
        + [
            copy.deepcopy(r)
            for r in v31_train
            if r["category"] in ("basic_facts", "abstention_open")
        ]
    )
    kept_reading = [copy.deepcopy(r) for r in v31_train if r["category"] == "extractive_multi"]
    kept_read_sents = {k for c, _ in v3._rag_parts(kept_reading) for k in v3.context_keys(c)}
    kept_read_pids = {str(r["passage_id"]) for r in kept_reading if r.get("passage_id")}
    kept_abst_multi: list[dict[str, Any]] = []
    for r in v31_train:
        if r["category"] != "abstention_multi":
            continue
        parts = v3.split_rag_prompt(r["messages"][1]["content"])
        assert parts is not None
        sw = shared_word_count(parts[0], parts[1])
        pid = str(r.get("passage_id", ""))
        if sw >= 1 and pid not in kept_read_pids and kept_read_sents.isdisjoint(
            v3.context_keys(parts[0])
        ):
            rec = copy.deepcopy(r)
            rec["shared_words"] = sw
            kept_abst_multi.append(rec)

    print(
        f"Conservados de v3_1: conv={len(kept_conv)} | otros={len(kept_others)} | "
        f"extractive_multi={len(kept_reading)} | abstention_multi(sw>=1)={len(kept_abst_multi)}"
    )

    # 3. Carga textos reservados y pasajes completos de HF (revisiones exactas).
    reserved = load_reserved(REPO, out_dir)
    print("Cargando pasajes de SQuAD, SQuAD-ES, MLQA y XQuAD (revisiones fijadas)...")
    all_passages = v3.load_passages()

    # Excluye también traducciones cross-lingües de pasajes reservados.
    for passages in all_passages.values():
        for p in passages:
            if not reserved["sentences"].isdisjoint(v3.context_keys(p.context)) or any(
                v3.match_key(v3._clean(q.question)) in reserved["questions"] for q in p.qas
            ):
                reserved["ids"].update(p.ids)

    # Marca como usados los pasajes, oraciones y preguntas ya presentes en los conservados.
    used_ids: set[str] = set(reserved["ids"])
    used_sentences: set[str] = set()
    used_questions: set[str] = set()
    for r in kept_reading + kept_abst_multi:
        if r.get("passage_id"):
            used_ids.add(str(r["passage_id"]))
        parts = v3.split_rag_prompt(r["messages"][1]["content"])
        assert parts is not None
        used_sentences.update(v3.context_keys(parts[0]))
        used_questions.add(v3.match_key(parts[1]))
    # Expande `used_ids` cross-lingüemente para los pasajes ya conservados de v3_1.
    for passages in all_passages.values():
        for p in passages:
            if (
                not used_ids.isdisjoint(p.ids)
                or not used_sentences.isdisjoint(v3.context_keys(p.context))
                or any(v3.match_key(v3._clean(q.question)) in used_questions for q in p.qas)
            ):
                used_ids.update(p.ids)

    for passages in all_passages.values():
        rng.shuffle(passages)

    # 4. Prepara candidatos con margen para poder filtrar preentrenamiento en una sola pasada.
    kept_read_pos = Counter((r["language"], r["answer_position"]) for r in kept_reading)
    need_read_pos: dict[tuple[str, str], int] = {}
    for lang, total_lang in READING_TOTAL.items():
        per_pos = total_lang // 3
        for pos in v3.POSITIONS:
            need_read_pos[(lang, pos)] = per_pos - kept_read_pos[(lang, pos)]

    print("Generando candidatos de Lectura (extractive_multi, 2–6 oraciones)...")
    read_candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for lang, caps in READING_SOURCE_CAPS.items():
        remaining_lang = sum(need_read_pos[(lang, p)] for p in v3.POSITIONS)
        for source, cap in caps:
            # Con margen ~20% para absorber bajas por cruce con preentrenamiento.
            want_total = int(cap * 1.25) if cap is not None else int(remaining_lang * 1.25) + 60
            per_pos_target = max(1, (want_total + 2) // 3)
            got_pos: Counter[str] = Counter()
            for p in all_passages[source]:
                if all(got_pos[pos] >= per_pos_target for pos in v3.POSITIONS):
                    break
                if not used_ids.isdisjoint(p.ids):
                    continue
                p_keys = v3.context_keys(p.context)
                if not used_sentences.isdisjoint(p_keys):
                    continue
                qas = [q for q in p.qas if q.answer is not None]
                if not qas:
                    continue
                rng.shuffle(qas)
                taken = 0
                passage_rows: list[dict[str, Any]] = []
                for qa in qas:
                    q_key = v3.match_key(v3._clean(qa.question))
                    if q_key in used_questions:
                        continue
                    # Prioriza la posición menos cubierta en esta fuente.
                    pos_order = sorted(v3.POSITIONS, key=lambda pos: (got_pos[pos], rng.random()))
                    rec = None
                    chosen_pos = None
                    for pos in pos_order:
                        if got_pos[pos] >= per_pos_target:
                            continue
                        cand = v3.build_reading_record(
                            p,
                            qa,
                            position=pos,
                            index=len(passage_rows),
                            rng=rng,
                            tokenizer=tokenizer,
                            system_prompts=system_prompts,
                            max_seq_len=SEQ_LEN,
                        )
                        if cand is not None and not is_leaked(cand, reserved):
                            ctx, q_txt = v3.split_rag_prompt(cand["messages"][1]["content"]) or (
                                "",
                                "",
                            )
                            if (
                                v3.MIN_SENTENCES
                                <= line_aware_sentence_count(ctx)
                                <= v3.MAX_SENTENCES
                            ):
                                cand["shared_words"] = shared_word_count(ctx, q_txt)
                                rec = cand
                                chosen_pos = pos
                                break
                    if rec is None or chosen_pos is None:
                        continue
                    passage_rows.append(rec)
                    got_pos[chosen_pos] += 1
                    used_questions.add(q_key)
                    taken += 1
                    if taken >= v3.MAX_QA_PER_PASSAGE:
                        break
                if passage_rows:
                    used_ids.update(p.ids)
                    used_sentences.update(p_keys)
                    for rec in passage_rows:
                        read_candidates[(source, str(rec["answer_position"]))].append(rec)
            got_sum = sum(got_pos.values())
            print(f"  lectura {source}: candidatos={got_sum} ({dict(got_pos)})")

    print("Generando candidatos de Abstención difícil (abstention_multi, is_impossible)...")
    kept_am_lang = Counter(r["language"] for r in kept_abst_multi)
    am_candidates: dict[str, list[dict[str, Any]]] = {"es": [], "en": []}
    for source in ("squad_es_v2", "squad_v2_en"):
        lang = v3.SOURCE_LANGUAGE[source]
        need = ABST_MULTI_TOTAL[lang] - kept_am_lang[lang]
        # Margen 3x para poder igualar la distribución de shared_words con Lectura.
        want = need * 3 + 100
        for p in all_passages[source]:
            if len(am_candidates[lang]) >= want:
                break
            if not used_ids.isdisjoint(p.ids):
                continue
            p_keys = v3.context_keys(p.context)
            if not used_sentences.isdisjoint(p_keys):
                continue
            qas = [q for q in p.qas if q.answer is None]
            if not qas:
                continue
            rng.shuffle(qas)
            taken = 0
            passage_rows = []
            for qa in qas:
                q_key = v3.match_key(v3._clean(qa.question))
                if q_key in used_questions:
                    continue
                rec = build_abstention_multi_candidate(
                    p, qa, rng=rng, tokenizer=tokenizer, system_prompts=system_prompts
                )
                if rec is None or is_leaked(rec, reserved):
                    continue
                passage_rows.append(rec)
                used_questions.add(q_key)
                taken += 1
                if taken >= v3.MAX_QA_PER_PASSAGE:
                    break
            if passage_rows:
                used_ids.update(p.ids)
                used_sentences.update(p_keys)
                am_candidates[lang].extend(passage_rows)
        print(f"  abstention_multi {source}: candidatos={len(am_candidates[lang])}")

    print("Generando candidatos de Abstención difícil (abstention_removed)...")
    rem_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rem_filter_stats: Counter[str] = Counter()
    for lang, caps in REMOVED_SOURCE_CAPS.items():
        need_lang = ABST_REMOVED_TOTAL[lang]
        for source, cap in caps:
            want = int(cap * 2.5) if cap is not None else need_lang * 3 + 100
            for p in all_passages[source]:
                if len(rem_candidates[source]) >= want:
                    break
                if not used_ids.isdisjoint(p.ids):
                    continue
                p_keys = v3.context_keys(p.context)
                if not used_sentences.isdisjoint(p_keys):
                    continue
                qas = [q for q in p.qas if q.answer is not None]
                if not qas:
                    continue
                rng.shuffle(qas)
                taken = 0
                passage_rows = []
                for qa in qas:
                    q_key = v3.match_key(v3._clean(qa.question))
                    if q_key in used_questions:
                        continue
                    rec = build_abstention_removed_candidate(
                        p,
                        qa,
                        rng=rng,
                        tokenizer=tokenizer,
                        system_prompts=system_prompts,
                        filter_stats=rem_filter_stats,
                    )
                    if rec is None or is_leaked(rec, reserved):
                        continue
                    passage_rows.append(rec)
                    used_questions.add(q_key)
                    taken += 1
                    if taken >= v3.MAX_QA_PER_PASSAGE:
                        break
                if passage_rows:
                    used_ids.update(p.ids)
                    used_sentences.update(p_keys)
                    rem_candidates[source].extend(passage_rows)
            print(f"  abstention_removed {source}: candidatos={len(rem_candidates[source])}")
    print(f"  filtros abstention_removed: {dict(sorted(rem_filter_stats.items()))}")

    print("Generando candidatos de Abstención aleatoria (abstention_random, 2–6 oraciones)...")
    rand_candidates: dict[str, list[dict[str, Any]]] = {"es": [], "en": []}
    for lang, sources in RANDOM_SOURCES.items():
        want = int(ABST_RANDOM_TOTAL[lang] * 1.35) + 80
        # Primero recolecta lecturas limpias de 2–6 oraciones de pasajes sin usar.
        readings: list[v31.Reading] = []
        for source in sources:
            cap_src = want // 3 if source == "mlqa_es" else want
            got_src = 0
            for p in all_passages[source]:
                if len(readings) >= want or got_src >= cap_src:
                    break
                if not used_ids.isdisjoint(p.ids):
                    continue
                p_keys = v3.context_keys(p.context)
                if not used_sentences.isdisjoint(p_keys):
                    continue
                qas = [q for q in p.qas if q.answer is not None]
                if not qas:
                    continue
                rng.shuffle(qas)
                for qa in qas:
                    q_key = v3.match_key(v3._clean(qa.question))
                    if q_key in used_questions:
                        continue
                    rec = v3.build_reading_record(
                        p,
                        qa,
                        position=None,
                        index=len(readings),
                        rng=rng,
                        tokenizer=tokenizer,
                        system_prompts=system_prompts,
                        max_seq_len=SEQ_LEN,
                    )
                    if rec is None or is_leaked(rec, reserved):
                        continue
                    ctx, _ = v3.split_rag_prompt(rec["messages"][1]["content"]) or ("", "")
                    if not (v3.MIN_SENTENCES <= line_aware_sentence_count(ctx) <= v3.MAX_SENTENCES):
                        continue
                    readings.append(v31.parse_reading(rec))
                    used_ids.update(p.ids)
                    used_sentences.update(p_keys)
                    used_questions.add(q_key)
                    got_src += 1
                    break

        # Empareja cada contexto con una pregunta aleatoria (reutiliza `v31.take_question`).
        unused_q = rng.sample(readings, len(readings))
        for base in readings:
            try:
                asked = v31.take_question(base, "random", unused_q, frozenset())
            except RuntimeError:
                continue
            rec = make_abstention_record(
                record_id=f"probe_mezcla_rand_{base.record['id']}__{asked.record['id']}",
                source=base.record["source"],
                license_name=" + ".join(
                    sorted({str(base.record["license"]), str(asked.record["license"])})
                ),
                language=lang,
                category="abstention_random",
                passage_id=str(base.record["passage_id"]),
                context=base.context,
                question=asked.question,
                system_prompt=system_prompts[lang],
                tokenizer=tokenizer,
            )
            if rec is not None and not is_leaked(rec, reserved):
                rand_candidates[lang].append(rec)
        print(f"  abstention_random {lang}: candidatos={len(rand_candidates[lang])}")

    # 5. Una sola pasada contra val/test del preentrenamiento sobre TODOS los candidatos nuevos.
    all_new_candidates = (
        [r for rows in read_candidates.values() for r in rows]
        + [r for rows in am_candidates.values() for r in rows]
        + [r for rows in rem_candidates.values() for r in rows]
        + [r for rows in rand_candidates.values() for r in rows]
    )
    print(f"Cruzando {len(all_new_candidates)} candidatos nuevos con preentrenamiento...")
    pretrain_hits = v3.pretrain_overlaps(
        all_new_candidates, v3.pretrain_texts(REPO / v3.PRETRAIN_DIR, tokenizer)
    )
    clean_pt = {id(r) for r, hit in zip(all_new_candidates, pretrain_hits, strict=True) if not hit}
    print(f"  descartados por cruce con preentrenamiento: {sum(pretrain_hits)}")

    # 6. Selección final exacta: primero Lectura (balanceada por posición).
    selected_new_reading: list[dict[str, Any]] = []
    for lang, caps in READING_SOURCE_CAPS.items():
        rem_pos = {pos: need_read_pos[(lang, pos)] for pos in v3.POSITIONS}
        for source, cap in caps:
            if cap is not None:
                # Reparte el tope de la fuente en tercios entre las tres posiciones.
                base_q, extra = divmod(cap, 3)
                for idx_p, pos in enumerate(v3.POSITIONS):
                    want_p = min(rem_pos[pos], base_q + (1 if idx_p < extra else 0))
                    pool = [r for r in read_candidates[(source, pos)] if id(r) in clean_pt]
                    rng.shuffle(pool)
                    take = pool[:want_p]
                    selected_new_reading.extend(take)
                    rem_pos[pos] -= len(take)
            else:
                for pos in v3.POSITIONS:
                    want_p = rem_pos[pos]
                    pool = [r for r in read_candidates[(source, pos)] if id(r) in clean_pt]
                    rng.shuffle(pool)
                    if len(pool) < want_p:
                        raise RuntimeError(
                            f"Faltan candidatos limpios de lectura en {source}/{pos}: "
                            f"{len(pool)} < {want_p}"
                        )
                    selected_new_reading.extend(pool[:want_p])
                    rem_pos[pos] = 0
        if any(rem_pos.values()):
            raise RuntimeError(f"Posiciones incompletas en lectura {lang}: {rem_pos}")

    final_reading = kept_reading + selected_new_reading

    # Calcula la distribución objetivo de shared_words (sw >= 1) de Lectura por idioma.
    reading_sw_ratios: dict[str, dict[str, float]] = {}
    for lang in ("es", "en"):
        sw_counts = Counter(
            sw_bucket(
                shared_word_count(
                    *(v3.split_rag_prompt(r["messages"][1]["content"]) or ("", ""))
                )
            )
            for r in final_reading
            if r["language"] == lang
        )
        pos_total = sum(sw_counts[b] for b in SW_BUCKETS)
        reading_sw_ratios[lang] = {b: sw_counts[b] / pos_total for b in SW_BUCKETS}

    # 7. Selección final exacta de abstention_multi y abstention_removed igualando shared_words.
    selected_new_am: list[dict[str, Any]] = []
    for lang in ("es", "en"):
        need = ABST_MULTI_TOTAL[lang] - kept_am_lang[lang]
        existing_b = Counter(
            sw_bucket(int(r["shared_words"])) for r in kept_abst_multi if r["language"] == lang
        )
        pool = [r for r in am_candidates[lang] if id(r) in clean_pt]
        selected_new_am.extend(
            select_matched_sw(pool, need, reading_sw_ratios[lang], existing_b, rng)
        )

    selected_new_rem: list[dict[str, Any]] = []
    for lang, caps in REMOVED_SOURCE_CAPS.items():
        # Primero toma hasta el tope de fuentes secundarias, luego completa con SQuAD ajustando sw.
        need_total = ABST_REMOVED_TOTAL[lang]
        taken_secondary: list[dict[str, Any]] = []
        for source, cap in caps:
            pool = [r for r in rem_candidates[source] if id(r) in clean_pt]
            if cap is not None:
                rng.shuffle(pool)
                take = select_matched_sw(
                    pool,
                    min(cap, len(pool)),
                    reading_sw_ratios[lang],
                    Counter(),
                    rng,
                )
                taken_secondary.extend(take)
            else:
                need_rest = need_total - len(taken_secondary)
                existing_b = Counter(sw_bucket(int(r["shared_words"])) for r in taken_secondary)
                taken_main = select_matched_sw(
                    pool, need_rest, reading_sw_ratios[lang], existing_b, rng
                )
                selected_new_rem.extend(taken_secondary + taken_main)

    # 8. Selección final exacta de abstention_random.
    selected_new_rand: list[dict[str, Any]] = []
    for lang in ("es", "en"):
        pool = [r for r in rand_candidates[lang] if id(r) in clean_pt]
        rng.shuffle(pool)
        need = ABST_RANDOM_TOTAL[lang]
        if len(pool) < need:
            raise RuntimeError(f"Faltan abstention_random limpios en {lang}: {len(pool)} < {need}")
        selected_new_rand.extend(pool[:need])

    # 9. Ensamblado final, barajado determinista y recuento de tokens.
    train = (
        kept_conv
        + kept_others
        + final_reading
        + kept_abst_multi
        + selected_new_am
        + selected_new_rem
        + selected_new_rand
    )
    rng.shuffle(train)

    # Recuenta tokens y valida que 0 ejemplos superan SEQ_LEN = 1024.
    v31.recount_tokens(train, tokenizer, SEQ_LEN)
    exceeding_1024 = sum(r["total_tokens"] > SEQ_LEN for r in train)
    if exceeding_1024:
        raise RuntimeError(f"{exceeding_1024} ejemplos superan {SEQ_LEN} tokens.")

    # 10. Verificaciones exhaustivas de integridad y cero fuga.
    print("Ejecutando verificaciones finales de solapamiento y calidad...")
    leaks_val_dev = v31.find_leaks(train, val_dev)
    leaks_all_heldout = v31.find_leaks(train, reserved["heldout"])

    # Cruce de pasajes por ID (cross-lingüe) con val_sft_dev y heldout.
    train_passage_ids = {str(r["passage_id"]) for r in train if r.get("passage_id")}
    val_passage_ids = {str(r["passage_id"]) for r in val_dev if r.get("passage_id")}
    heldout_passage_ids = {str(r["passage_id"]) for r in reserved["heldout"] if r.get("passage_id")}

    # Cruce de lectura vs abstención dentro de train (pasajes disjuntos).
    read_sents = {
        k
        for c, _ in v3._rag_parts(final_reading)
        for k in v3.context_keys(c)
    }
    abst_all = kept_abst_multi + selected_new_am + selected_new_rem + selected_new_rand
    abst_sents = {k for c, _ in v3._rag_parts(abst_all) for k in v3.context_keys(c)}

    # Verificación final de 0 cruce con val/test del preentrenamiento en TODO train.
    pt_overlaps_final = sum(
        v3.pretrain_overlaps(train, v3.pretrain_texts(REPO / v3.PRETRAIN_DIR, tokenizer))
    )

    # Verifica evals públicas (chat_eval_v1 + factual_rag_eval_v1) sobre todos los nuevos.
    new_records = selected_new_reading + selected_new_am + selected_new_rem + selected_new_rand
    new_leaked_eval = sum(is_leaked(r, reserved) for r in new_records)

    # Verifica que TODOS los ejemplos de lectura y abstención tengan 2–6 oraciones y frase correcta.
    bad_sent_read = sum(
        not (
            v3.MIN_SENTENCES
            <= line_aware_sentence_count(v3.split_rag_prompt(r["messages"][1]["content"])[0])  # type: ignore[index]
            <= v3.MAX_SENTENCES
        )
        for r in final_reading
    )
    bad_sent_abst = sum(
        not (
            v3.MIN_SENTENCES
            <= line_aware_sentence_count(v3.split_rag_prompt(r["messages"][1]["content"])[0])  # type: ignore[index]
            <= v3.MAX_SENTENCES
        )
        for r in abst_all
    )
    bad_refusal = sum(
        r["messages"][-1]["content"] != v31.REFUSALS[r["language"]] for r in abst_all
    )
    bad_removed_sent = sum(
        any(
            has_bad_removed_sentence(
                [
                    ctx[a:b].strip()
                    for ctx in [v3.split_rag_prompt(r["messages"][1]["content"])[0]]  # type: ignore[index]
                    for a, b in v3.split_sentences(ctx)
                ]
            )
        )
        for r in selected_new_rem
    )

    overlap_checks = {
        "train_vs_val_sft_dev": leaks_val_dev,
        "train_vs_val_sft_dev_passage_ids": len(train_passage_ids & val_passage_ids),
        "train_vs_all_heldout_sft": leaks_all_heldout,
        "train_vs_all_heldout_passage_ids": len(train_passage_ids & heldout_passage_ids),
        "new_vs_reserved_evals_and_ngrams": new_leaked_eval,
        "train_vs_pretrain_val_test": pt_overlaps_final,
        "internal_reading_vs_abstention_sentences": len(read_sents & abst_sents),
        "bad_sentence_count_reading": bad_sent_read,
        "bad_sentence_count_abstention": bad_sent_abst,
        "bad_refusal_phrase": bad_refusal,
        "bad_removed_sentence_fragment_or_abbr": bad_removed_sent,
    }
    flat_nonzero = [
        k
        for k, v in overlap_checks.items()
        if (any(v.values()) if isinstance(v, dict) else v != 0)
    ]
    if flat_nonzero:
        raise RuntimeError(f"Verificación fallida, no se escribió nada: {overlap_checks}")

    # 11. Escritura atómica en data/sft/probe_mezcla y copia exacta de val_es/val_en.
    out_dir.mkdir(parents=True, exist_ok=True)
    checksums = {"train.jsonl": v3.v2._write_jsonl(out_dir / "train.jsonl", train)}
    for name in ("val_es.jsonl", "val_en.jsonl"):
        shutil.copyfile(source_dir / name, out_dir / name)
        checksums[name] = compute_file_sha256(out_dir / name)
        if checksums[name] != compute_file_sha256(source_dir / name):
            raise RuntimeError(f"La copia de {name} no es idéntica.")

    # 12. Métricas detalladas para manifest.json y summary.json.
    total_n = len(train)
    total_tok = sum(int(r["total_tokens"]) for r in train)
    total_sup = sum(int(r["supervised_tokens"]) for r in train)
    lengths = sorted(int(r["total_tokens"]) for r in train)

    def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        sup = sum(int(r["supervised_tokens"]) for r in rows)
        return {
            "examples": n,
            "pct_examples": round(100.0 * n / total_n, 2),
            "by_language": dict(sorted(Counter(r["language"] for r in rows).items())),
            "supervised_tokens": sup,
            "pct_supervised_tokens": round(100.0 * sup / total_sup, 2),
            "mean_supervised_tokens": round(sup / n, 2) if n else 0.0,
        }

    by_group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train:
        by_group_rows[group_of(r["category"])].append(r)
        by_cat_rows[r["category"]].append(r)

    abst_hard = kept_abst_multi + selected_new_am + selected_new_rem
    reading_pos = Counter(f"{r['language']}|{r['answer_position']}" for r in final_reading)
    reading_sents = Counter(
        line_aware_sentence_count(v3.split_rag_prompt(r["messages"][1]["content"])[0])  # type: ignore[index]
        for r in final_reading
    )
    abst_sents_dist = Counter(
        line_aware_sentence_count(v3.split_rag_prompt(r["messages"][1]["content"])[0])  # type: ignore[index]
        for r in abst_all
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "probe": True,
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "total_examples": total_n,
        "by_language": dict(sorted(Counter(r["language"] for r in train).items())),
        "total_tokens": total_tok,
        "supervised_tokens": total_sup,
        "token_length_stats": {
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "p95": lengths[int(0.95 * len(lengths))],
            "max": lengths[-1],
            "exceeding_1024": exceeding_1024,
            "truncated": 0,
        },
        "by_group": {
            g: summarize_subset(by_group_rows[g])
            for g in ("conversacion", "lectura", "abstencion_con_contexto", "otros")
        },
        "by_category": {
            cat: summarize_subset(rows) for cat, rows in sorted(by_cat_rows.items())
        },
        "by_source_language": dict(
            sorted(Counter(f"{r['source']}|{r['language']}" for r in train).items())
        ),
        "by_category_source_language": dict(
            sorted(
                Counter(f"{r['category']}|{r['source']}|{r['language']}" for r in train).items()
            )
        ),
        "reading_answer_position": dict(sorted(reading_pos.items())),
        "reading_sentences_dist": {str(k): v for k, v in sorted(reading_sents.items())},
        "abstention_sentences_dist": {str(k): v for k, v in sorted(abst_sents_dist.items())},
        "shared_words": {
            "lectura_all": sw_distribution(final_reading),
            "lectura_es": sw_distribution([r for r in final_reading if r["language"] == "es"]),
            "lectura_en": sw_distribution([r for r in final_reading if r["language"] == "en"]),
            "abstencion_dificil_all": sw_distribution(abst_hard),
            "abstencion_dificil_es": sw_distribution(
                [r for r in abst_hard if r["language"] == "es"]
            ),
            "abstencion_dificil_en": sw_distribution(
                [r for r in abst_hard if r["language"] == "en"]
            ),
            "abstention_multi": sw_distribution(kept_abst_multi + selected_new_am),
            "abstention_removed": sw_distribution(selected_new_rem),
            "abstencion_aleatoria_all": sw_distribution(selected_new_rand),
            "abstencion_aleatoria_es": sw_distribution(
                [r for r in selected_new_rand if r["language"] == "es"]
            ),
            "abstencion_aleatoria_en": sw_distribution(
                [r for r in selected_new_rand if r["language"] == "en"]
            ),
        },
        "abstention_removed_filter_stats": dict(sorted(rem_filter_stats.items())),
        "overlap_checks": overlap_checks,
        "blind_eval_overlap": "pendiente del custodio",
        "checksums_sha256": checksums,
    }

    dirty = get_git_dirty_files(REPO)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "probe": True,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "git_commit": get_git_commit(REPO),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "seed": SEED,
        "identity_repeat_factor": IDENTITY_REPEATS,
        "language_switch_repeat_factor": LANG_SWITCH_REPEATS,
        "dataset_revisions": v3.REVISIONS,
        "input_sha256": {
            path.relative_to(REPO).as_posix(): compute_file_sha256(path)
            for path in (
                Path(__file__).resolve(),
                REPO / "scripts/prepare_sft_v3.py",
                REPO / "scripts/prepare_sft_v3_1.py",
                REPO / "scripts/make_probe_orden.py",
                REPO / args.config,
                tokenizer_dir / "tokenizer.json",
                source_dir / "train.jsonl",
                source_dir / "val_es.jsonl",
                source_dir / "val_en.jsonl",
            )
        },
        "kept_from_v3_1": {
            "conversacion": len(kept_conv),
            "otros": len(kept_others),
            "extractive_multi": len(kept_reading),
            "abstention_multi": len(kept_abst_multi),
        },
        "new_examples": {
            "extractive_multi": len(selected_new_reading),
            "abstention_multi": len(selected_new_am),
            "abstention_removed": len(selected_new_rem),
            "abstention_random": len(selected_new_rand),
        },
        "val_examples": len(val_dev),
        "summary_sha256": "",
        **{
            k: summary[k]
            for k in (
                "total_examples",
                "by_language",
                "total_tokens",
                "supervised_tokens",
                "token_length_stats",
                "by_group",
                "by_category",
                "abstention_removed_filter_stats",
                "overlap_checks",
                "blind_eval_overlap",
                "checksums_sha256",
            )
        },
    }

    summary_text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    manifest["summary_sha256"] = hashlib.sha256(summary_text.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nListo en {round(time.perf_counter() - t0, 1)} s → {out_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
