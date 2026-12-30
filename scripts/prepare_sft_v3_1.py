"""Construye `data/sft/v3_1` a partir de `data/sft/v3`, sin red (Fase 20, EXP-20-SFT-DATA-002).

Corrige la copia de una oración del contexto sin usar la pregunta: agrega abstenciones con
preguntas de otro pasaje y une contextos de dos en dos. `val_sft_dev` se copia byte por byte.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Set
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import prepare_sft_v3 as v3
from ciryn.config import load_project_config
from ciryn.data.sft_dataset import encode_chat_example
from ciryn.evaluation.factual_eval import normalize_eval_text
from ciryn.inference.chat_manager import format_rag_context_prompt
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.training.tracker import get_git_commit, get_git_dirty_files

SEED = 2004
SOURCE_DIR = Path("data/sft/v3")
EXCLUDED_PAIRS = Path("configs/sft/sft_v3_1_excluded_pairs.txt")
EXCLUDED_ROWS = Path("configs/sft/sft_v3_1_excluded_rows.txt")
TRAIN_SHA256 = "7cbc02aea1895f2ccb8ae3085204442d8f156bc5513e0e023990f84f90c9fa8d"
REFUSALS = {
    "es": "No lo sé: el contexto local no menciona ese dato.",
    "en": "I don't know: the local context does not mention that detail.",
}
CONTRAST = {"es": {"hard": 193, "random": 192}, "en": {"hard": 157, "random": 158}}
JOINED = {"es": 650, "en": 550}
# Palabras de 4 o más letras (sin tildes) que no indican el tema.
STOPWORDS = frozenset(
    "como cual cuales cuando cuanto cuantos cuantas donde quien quienes para pero porque sobre "
    "entre desde hasta este esta estos estas esto aquel ella ellos ellas tiene tienen tenia "
    "fueron eran sido estaba estan habia otro otra otros otras segun tambien mismo muchos "
    "about after also been before being between both could does during each from have having "
    "into many more most much only other over same some such than that their them then there "
    "these they this those through under used very were what when where which while whom whose "
    "will with would".split()
)


@dataclass(frozen=True)
class Reading:
    """Ejemplo extractivo con sus partes ya separadas."""

    record: dict[str, Any]
    context: str
    question: str
    answer_key: str
    sentences: set[str]
    context_words: set[str]
    question_words: set[str]


def content_words(text: str) -> set[str]:
    return {w for w in v3.match_key(text).split() if len(w) >= 4 and w not in STOPWORDS}


def parse_reading(record: dict[str, Any]) -> Reading:
    _, user, reply = record["messages"]
    parts = v3.split_rag_prompt(user["content"])
    if parts is None:
        raise ValueError(f"Ejemplo extractivo sin contexto: {record['id']}")
    context, question = parts
    return Reading(
        record=record,
        context=context,
        question=question,
        answer_key=v3.match_key(reply["content"].partition(": ")[2]),
        sentences=v3.context_keys(context),
        context_words=content_words(context),
        question_words=content_words(question),
    )


def is_answerless(context: Reading, question: Reading) -> bool:
    """El contexto no comparte oraciones con el pasaje de la pregunta ni trae su respuesta."""
    return context.sentences.isdisjoint(question.sentences) and (
        question.answer_key not in v3.match_key(context.context)
    )


def mentions_open_assistant(record: dict[str, Any]) -> bool:
    return record["source"] == "oasst2" and any(
        m["role"] == "assistant" and "openassistant" in m["content"].casefold().replace(" ", "")
        for m in record["messages"]
    )


def unify_refusals(records: Iterable[dict[str, Any]]) -> None:
    for record in records:
        if record["category"] in ("abstention_contextual", "abstention_multi"):
            record["messages"][-1]["content"] = REFUSALS[record["language"]]


def derive(
    base: Reading, other: Reading, *, category: str, context: str, question: str, reply: str
) -> dict[str, Any]:
    """Ejemplo nuevo con el `system` de `base` y la licencia de los dos orígenes."""
    language = base.record["language"]
    return {
        "id": f"{category}_{base.record['id']}__{other.record['id']}",
        "source": base.record["source"],
        "license": " + ".join(sorted({base.record["license"], other.record["license"]})),
        "language": language,
        "category": category,
        "messages": [
            copy.deepcopy(base.record["messages"][0]),
            {
                "role": "user",
                "content": format_rag_context_prompt(question, context, language=language),
            },
            {"role": "assistant", "content": reply},
        ],
    }


def load_excluded_pairs(path: Path) -> set[tuple[str, str]]:
    """Pares `(id del contexto, id de la pregunta)` descartados al leerlos."""
    pairs = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            context_id, question_id = line.split()
            pairs.add((context_id, question_id))
    return pairs


def take_question(
    base: Reading, kind: str, unused: list[Reading], excluded: Set[tuple[str, str]]
) -> Reading:
    """Saca de `unused` una pregunta que `base` no responde; `hard`, la más parecida a él."""
    options = (
        q
        for q in unused
        if is_answerless(base, q) and (base.record["id"], q.record["id"]) not in excluded
    )
    if kind == "hard":
        asked = max(options, key=lambda q: len(base.context_words & q.question_words), default=None)
    else:
        asked = next(options, None)
    if asked is None:
        raise RuntimeError(f"Sin pregunta para el contexto de {base.record['id']}.")
    unused.remove(asked)
    return asked


def build_contrast(
    readings: list[Reading],
    quotas: dict[str, int],
    excluded: Set[tuple[str, str]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Abstenciones de un idioma y los ids que prestaron su contexto."""
    kinds = [kind for kind, count in quotas.items() for _ in range(count)]
    bases = rng.sample(readings, len(readings))[: len(kinds)]
    unused = rng.sample(readings, len(readings))
    if len(bases) < len(kinds):
        raise RuntimeError(f"Solo hay {len(bases)} de {len(kinds)} contextos.")
    asked = [
        take_question(base, kind, unused, frozenset())
        for base, kind in zip(bases, kinds, strict=True)
    ]
    # Los excluidos se cambian al final para no mover los demás pares.
    for i, base in enumerate(bases):
        if (base.record["id"], asked[i].record["id"]) in excluded:
            asked[i] = take_question(base, kinds[i], unused, excluded)

    rows = []
    for base, question, kind in zip(bases, asked, kinds, strict=True):
        row = derive(
            base,
            question,
            category="abstention_contrast",
            context=base.context,
            question=question.question,
            reply=REFUSALS[base.record["language"]],
        )
        row["contrast_type"] = kind
        row["shared_words"] = len(base.context_words & question.question_words)
        rows.append(row)
    return rows, {base.record["id"] for base in bases}


def join_contexts(
    readings: list[Reading], target: int, rng: random.Random
) -> dict[str, dict[str, Any]]:
    """`target` ejemplos con el contexto unido de dos, por id del ejemplo que reemplazan."""
    pool = rng.sample(readings, len(readings))
    joined: dict[str, dict[str, Any]] = {}
    while pool and len(joined) < target:
        first = pool.pop()
        second = next(
            (r for r in pool if is_answerless(first, r) and is_answerless(r, first)), None
        )
        if second is None:
            continue
        pool.remove(second)
        # Salto de línea, como une las fichas `ciryn.rag.retriever`.
        context = "\n".join(r.context for r in rng.sample([first, second], 2))
        for own, other in ((first, second), (second, first)):
            joined[own.record["id"]] = derive(
                own,
                other,
                category="extractive_joined",
                context=context,
                question=own.question,
                reply=own.record["messages"][-1]["content"],
            )
    if len(joined) != target:
        raise RuntimeError(f"Solo hay {len(joined)} de {target} ejemplos unidos.")
    return joined


def repeat_identity(records: list[dict[str, Any]], factor: int) -> list[dict[str, Any]]:
    """Cada ficha `identity` distinta queda exactamente `factor` veces."""
    cards = {r["id"]: r for r in records if r["category"] == "identity"}
    return [r for r in records if r["category"] != "identity"] + [
        copy.deepcopy(card) for card in cards.values() for _ in range(factor)
    ]


def build_train(
    records: list[dict[str, Any]],
    identity_repeat_factor: int,
    excluded: Set[tuple[str, str]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    if unknown := {i for pair in excluded for i in pair} - {r["id"] for r in records}:
        raise RuntimeError(f"Ids desconocidos en la lista de excluidos: {sorted(unknown)}")
    train = [r for r in records if not mentions_open_assistant(r)]
    unify_refusals(train)
    contrast: list[dict[str, Any]] = []
    joined: dict[str, dict[str, Any]] = {}
    for language in ("es", "en"):
        readings = [
            parse_reading(r)
            for r in train
            if r["language"] == language and r["category"] in ("extractive_qa", "extractive_multi")
        ]
        rows, kept_ids = build_contrast(readings, CONTRAST[language], excluded, rng)
        contrast += rows
        # Los que prestaron su contexto lo conservan con su pregunta original.
        free = [
            r
            for r in readings
            if r.record["category"] == "extractive_qa" and r.record["id"] not in kept_ids
        ]
        joined |= join_contexts(free, JOINED[language], rng)
    train = repeat_identity([joined.get(r["id"], r) for r in train], identity_repeat_factor)
    train += contrast
    rng.shuffle(train)
    return train


def remove_rows(records: list[dict[str, Any]], path: Path) -> list[dict[str, Any]]:
    """Quita los ids de `path`; falla si alguno no está exactamente una vez."""
    lines = path.read_text(encoding="utf-8").splitlines()
    ids = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    found = Counter(r["id"] for r in records)
    if wrong := sorted(i for i in ids if found[i] != 1):
        raise RuntimeError(f"Ids que no están una sola vez en train: {wrong}")
    return [r for r in records if r["id"] not in ids]


def recount_tokens(
    records: list[dict[str, Any]], tokenizer: CIRYNTokenizer, max_seq_len: int
) -> None:
    """Recalcula los tokens de cada ejemplo; falla si alguno no cabe entero."""
    for record in records:
        encoded = encode_chat_example(record["messages"], tokenizer, max_seq_len=max_seq_len)
        turns = sum(m["role"] == "assistant" for m in record["messages"])
        if encoded is None or encoded.turns_kept != turns:
            raise RuntimeError(f"Ejemplo truncado: {record['id']}")
        record["total_tokens"] = len(encoded.input_ids)
        record["supervised_tokens"] = encoded.num_supervised_tokens


def find_leaks(train: list[dict[str, Any]], val: list[dict[str, Any]]) -> dict[str, int]:
    """Oraciones de pasajes, preguntas y turnos de usuario que están en `train` y en `val`."""

    def keys(records: list[dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
        parts = v3._rag_parts(records)
        return (
            {key for context, _ in parts for key in v3.context_keys(context)},
            {normalize_eval_text(question) for _, question in parts},
            {key for record in records for key in v3.user_keys(record)},
        )

    names = ("pasajes", "preguntas", "mensajes_usuario")
    return {
        name: len(a & b) for name, a, b in zip(names, keys(train), keys(val), strict=True)
    }


def rows_sharing_text(train: list[dict[str, Any]], val: list[dict[str, Any]]) -> list[str]:
    """Ids de `train` con 13 palabras seguidas de algún mensaje de usuario de `val`."""

    def ngrams(record: dict[str, Any]) -> set[tuple[str, ...]]:
        return {
            gram
            for text in v3._user_texts(record)
            for gram in v3.v2._word_ngrams(v3.match_key(text), n=13, stride=1)
        }

    val_ngrams = {gram for record in val for gram in ngrams(record)}
    return [r["id"] for r in train if not val_ngrams.isdisjoint(ngrams(r))]


def counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Sin desgloses por fuente ni categoría, que `prepare_sft_v3.py` oculta por la suite ciega."""
    full = v3._counts(records)
    return {key: full[key] for key in ("examples", "by_language")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye `data/sft/v3_1` (Fase 20).")
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_base_50m_v3_1.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-20-SFT-DATA-002")
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / "configs" / "base.yaml",
        override_paths=(repo / "configs" / "model" / "base_50m.yaml", repo / args.config),
        env_file=repo / ".env",
    )
    assert cfg.sft is not None
    sft = cfg.sft
    source_dir = (repo / SOURCE_DIR).resolve()
    out_dir = (repo / sft.sft_data_dir).resolve()
    if out_dir == source_dir:
        raise RuntimeError(f"{SOURCE_DIR} no se puede sobrescribir.")
    if compute_file_sha256(source_dir / "train.jsonl") != TRAIN_SHA256:
        raise RuntimeError("data/sft/v3/train.jsonl no coincide con EXP-20-SFT-DATA-001.")
    tokenizer_dir = (repo / sft.tokenizer_dir).resolve()
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir, verify_checksum=True)

    source = v3.v2._load_jsonl(source_dir / "train.jsonl")
    val_names = ("val_es.jsonl", "val_en.jsonl")
    val = [r for name in val_names for r in v3.v2._load_jsonl(source_dir / name)]
    before = counts(source)
    before["total_tokens"] = sum(
        len(e.input_ids)
        for r in source
        if (e := encode_chat_example(r["messages"], tokenizer, max_seq_len=sft.seq_len))
    )
    removed = Counter(r["language"] for r in source if mentions_open_assistant(r))

    excluded = load_excluded_pairs(repo / EXCLUDED_PAIRS)
    train = build_train(source, sft.identity_repeat_factor, excluded, random.Random(SEED))
    built = len(train)
    train = remove_rows(train, repo / EXCLUDED_ROWS)
    recount_tokens(train, tokenizer, sft.seq_len)
    recount_tokens(copy.deepcopy(val), tokenizer, sft.seq_len)
    leaks = find_leaks(train, val)
    if any(leaks.values()):
        raise RuntimeError(f"Fugas entre train y val, no se escribió nada: {leaks}")
    # No detiene la construcción: también salta con plantillas de instrucción repetidas.
    sharing = rows_sharing_text(train, val)

    checksums = {"train.jsonl": v3.v2._write_jsonl(out_dir / "train.jsonl", train)}
    for name in val_names:
        shutil.copyfile(source_dir / name, out_dir / name)
        checksums[name] = compute_file_sha256(out_dir / name)
        if checksums[name] != compute_file_sha256(source_dir / name):
            raise RuntimeError(f"La copia de {name} no es idéntica.")

    contrast = [r for r in train if r["category"] == "abstention_contrast"]
    shared: dict[str, list[int]] = {}
    for r in contrast:
        shared.setdefault(r["contrast_type"], []).append(r["shared_words"])
    dirty = get_git_dirty_files(repo)
    # Solo conteos, semilla y SHA-256: nunca textos de los ejemplos.
    manifest = {
        "experiment_id": args.experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "git_commit": get_git_commit(repo),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "seed": SEED,
        "identity_repeat_factor": sft.identity_repeat_factor,
        "input_sha256": {
            path.relative_to(repo).as_posix(): compute_file_sha256(path)
            for path in (
                Path(__file__).resolve(),
                repo / "scripts" / "prepare_sft_v3.py",
                repo / args.config,
                repo / EXCLUDED_PAIRS,
                repo / EXCLUDED_ROWS,
                tokenizer_dir / "tokenizer.json",
                *(source_dir / name for name in ("train.jsonl", *val_names)),
            )
        },
        "train_before": before,
        "train_after": {**counts(train), "total_tokens": sum(r["total_tokens"] for r in train)},
        "val_examples": len(val),
        "removed_open_assistant": dict(sorted(removed.items())),
        "removed_rows": built - len(train),
        "abstention_contrast": {
            "by_type_lang": dict(
                sorted(Counter(f"{r['contrast_type']}|{r['language']}" for r in contrast).items())
            ),
            "excluded_pairs": len(excluded),
            "mean_shared_words": {k: round(sum(v) / len(v), 2) for k, v in sorted(shared.items())},
        },
        "leaks_verified": leaks,
        "train_rows_sharing_13_words_with_val": len(sharing),
        "truncated": 0,
        "not_rechecked": "cruce con la suite ciega y con val/test del preentrenamiento",
        "checksums_sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    experiments_dir = repo / cfg.paths.experiments_dir
    tracker = ExperimentTracker(experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("Comparten 13 palabras con val:", *sharing, sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
