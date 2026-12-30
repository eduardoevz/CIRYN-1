"""Genera los datos A/B de `EXP-20-SFT-PROBE-PARES` fuera del repositorio (Fase 20).

A y B tienen las mismas preguntas y respuestas. Solo cambia el contexto de las preguntas sin
respuesta nuevas: en A es otro pasaje sin palabras en común; en B es el pasaje original.
No entrena ni sube nada.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 2005
PAIRS_PER_LANGUAGE = 250
EXTRA_CANDIDATES = 100
ABSTENTIONS = ("abstention_contextual", "abstention_multi", "abstention_contrast")
READINGS = ("extractive_qa", "extractive_multi", "extractive_joined")
SOURCES = ("squad_es_v2", "squad_v2_en")


def dump(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Ruta del repositorio CIRYN-1.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("/tmp/ciryn_probe_pares/dataset")
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    if out == repo or repo in out.parents:
        raise RuntimeError("La salida debe quedar fuera del repositorio.")
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"La carpeta de salida ya contiene archivos: {out}")

    sys.path[:0] = [str(repo / "scripts"), str(repo / "src")]
    import yaml

    import make_probe_orden as previous
    import prepare_sft_v3 as v3
    import prepare_sft_v3_1 as v31
    from ciryn.data.language import detect_document_language
    from ciryn.data.pii import mask_pii
    from ciryn.data.sft_dataset import encode_chat_example
    from ciryn.inference.chat_manager import format_rag_context_prompt
    from ciryn.tokenizer import CIRYNTokenizer

    rng = random.Random(SEED)
    source_dir = repo / "data/sft/v3_1"
    original: dict[str, list[str]] = {}
    for name, expected in previous.SHA256.items():
        raw = (source_dir / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"SHA-256 distinto: {name}.jsonl")
        original[name] = raw.decode("utf-8").rstrip("\n").split("\n")

    train = [json.loads(line) for line in original["train"]]
    chosen = previous.stratified_indices(train, previous.SAMPLE_SIZE, previous.SEED)
    base = [original["train"][i] for i in chosen]
    base_records = [train[i] for i in chosen]
    tokenizer = CIRYNTokenizer.from_dir(
        repo / "artifacts/tokenizer/ciryn_tok_v1", verify_checksum=True
    )

    # Reservados: validación y test SFT históricos, y las evaluaciones públicas.
    heldout_files = sorted(
        p
        for name in ("val_es.jsonl", "val_en.jsonl", "test.jsonl")
        for p in (repo / "data/sft").glob(f"*/{name}")
    )
    for version in ("v1", "v1_stage2"):
        if not any(p.parent.name == version for p in heldout_files):
            raise RuntimeError(f"Faltan datos reservados de data/sft/{version}.")
    heldout = [
        json.loads(line)
        for p in heldout_files
        for line in p.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]

    reserved_parts = v3._rag_parts(heldout)
    reserved_texts = {v3.match_key(t) for r in heldout for t in v3._user_texts(r)}
    reserved_sentences = {k for c, _ in reserved_parts for k in v3.context_keys(c)}
    reserved_questions = {v3.match_key(q) for _, q in reserved_parts}
    reserved_ids = {str(r["passage_id"]) for r in heldout if r.get("passage_id")}
    reserved_grams = {
        g
        for r in heldout
        for m in r["messages"]
        if m["role"] != "system"
        for g in v3.v2._word_ngrams(v3.match_key(str(m["content"])), n=13, stride=1)
    }

    def reserve_text(text: str) -> None:
        reserved_texts.add(v3.match_key(text))
        reserved_grams.update(v3.v2._word_ngrams(v3.match_key(text), n=13, stride=1))

    for r in heldout:
        for m in r["messages"]:
            if m["role"] == "user":
                reserve_text(str(m["content"]))
    for r_context, r_question in reserved_parts:
        reserve_text(r_context)
        reserve_text(r_question)

    chat = yaml.safe_load(
        (repo / "configs/eval/chat_eval_v1.yaml").read_text(encoding="utf-8")
    )
    factual = yaml.safe_load(
        (repo / "configs/eval/factual_rag_eval_v1.yaml").read_text(encoding="utf-8")
    )
    for item in chat["prompts"]:
        for text in v3._user_texts(item):
            reserve_text(text)
    for item in factual["prompts"]:
        reserved_questions.add(v3.match_key(str(item["question"])))
        reserve_text(str(item["question"]))
        if item.get("context"):
            reserve_text(str(item["context"]))
            reserved_sentences.update(v3.context_keys(str(item["context"])))

    def grams(record: dict[str, Any]) -> set[tuple[str, ...]]:
        return {
            g
            for m in record["messages"]
            if m["role"] != "system"
            for g in v3.v2._word_ngrams(v3.match_key(str(m["content"])), n=13, stride=1)
        }

    # Conserva las cantidades por idioma: abstención reemplaza abstención y lectura, lectura.
    slots: dict[str, dict[str, list[int]]] = {}
    systems: dict[str, dict[str, str]] = {}
    for source in SOURCES:
        lang = v3.SOURCE_LANGUAGE[source]
        abst = [
            i
            for i, r in enumerate(base_records)
            if r["language"] == lang and r.get("category") in ABSTENTIONS
        ]
        read = [
            i
            for i, r in enumerate(base_records)
            if r["language"] == lang and r.get("category") in READINGS
        ]
        if min(len(abst), len(read)) < PAIRS_PER_LANGUAGE:
            raise RuntimeError(
                f"No hay suficientes ejemplos para reemplazar en {lang}."
            )
        if not read or base_records[read[0]]["messages"][0]["role"] != "system":
            raise RuntimeError(f"No se encontró el mensaje system de {lang}.")
        systems[lang] = copy.deepcopy(base_records[read[0]]["messages"][0])
        slots[lang] = {
            "abstention": sorted(rng.sample(abst, PAIRS_PER_LANGUAGE)),
            "reading": sorted(rng.sample(read, PAIRS_PER_LANGUAGE)),
        }

    print("Cargando SQuAD v2 en español e inglés...")
    all_passages = v3.load_passages()

    # Excluye también los pasajes traducidos de una pregunta reservada.
    for passages in all_passages.values():
        for p in passages:
            if not reserved_sentences.isdisjoint(v3.context_keys(p.context)) or any(
                v3.match_key(v3._clean(q.question)) in reserved_questions for q in p.qas
            ):
                reserved_ids.update(p.ids)

    def make(
        p: Any, qa: Any, context: str, reply: str, *, answerable: bool
    ) -> dict[str, Any]:
        lang = v3.SOURCE_LANGUAGE[p.source]
        category = "extractive_multi" if answerable else "abstention_multi"
        return {
            "id": f"probe_pares_{'lectura' if answerable else 'abstencion'}_{p.source}_{qa.qid}",
            "source": p.source,
            "license": v3.LICENSES[p.source],
            "language": lang,
            "category": category,
            "passage_id": min(p.ids),
            "sentences": len(v3.split_sentences(context)),
            "messages": [
                copy.deepcopy(systems[lang]),
                {
                    "role": "user",
                    "content": format_rag_context_prompt(
                        v3._clean(qa.question), context, language=lang
                    ),
                },
                {"role": "assistant", "content": reply},
            ],
        }

    def fits(record: dict[str, Any]) -> bool:
        e = encode_chat_example(
            record["messages"],
            tokenizer,
            max_seq_len=previous.SEQ_LEN,
            language=record["language"],
            source=record["source"],
        )
        if (
            e is None
            or e.turns_kept != 1
            or e.num_supervised_tokens > v3.MAX_SUPERVISED_TOKENS
        ):
            return False
        record["total_tokens"] = len(e.input_ids)
        record["supervised_tokens"] = e.num_supervised_tokens
        return True

    def leaked(record: dict[str, Any]) -> bool:
        parts = v3._rag_parts([record])
        texts = [t for c, q in parts for t in (c, q)] + v3._user_texts(record)
        return (
            any(v3.match_key(t) in reserved_texts for t in texts)
            or any(v3.match_key(q) in reserved_questions for _, q in parts)
            or any(
                not reserved_sentences.isdisjoint(v3.context_keys(c)) for c, _ in parts
            )
            or not reserved_grams.isdisjoint(grams(record))
        )

    used_ids: set[str] = set(reserved_ids)
    used_sentences: set[str] = set()
    used_questions: set[str] = set()
    candidates: dict[str, list[dict[str, Any]]] = {}

    for source in SOURCES:
        lang = v3.SOURCE_LANGUAGE[source]
        passages = list(all_passages[source])
        rng.shuffle(passages)
        pool: list[dict[str, Any]] = []
        candidates[lang] = pool
        for p in passages:
            if len(pool) >= PAIRS_PER_LANGUAGE + EXTRA_CANDIDATES:
                break
            if not used_ids.isdisjoint(p.ids):
                continue
            spans = v3.split_sentences(p.context)
            if not v3.MIN_SENTENCES <= len(spans) <= v3.MAX_SENTENCES:
                continue
            sentences = [v3._clean(p.context[a:b]) for a, b in spans]
            # Se usa el pasaje completo para conservar la relación de la pregunta sin respuesta.
            context = " ".join(sentences)
            if any(mask_pii(context)[1].values()):
                continue
            keys = v3.context_keys(context)
            if not used_sentences.isdisjoint(keys) or not reserved_sentences.isdisjoint(
                keys
            ):
                continue
            cw = v31.content_words(context)
            qas = list(p.qas)
            rng.shuffle(qas)
            qas = [
                q
                for q in qas
                if 10 <= len(v3._clean(q.question)) <= 260
                and not any(mask_pii(q.question)[1].values())
                and v3.match_key(v3._clean(q.question)) not in used_questions
            ]
            answerable = [q for q in qas if q.answer is not None]
            unanswerable = [
                q
                for q in qas
                if q.answer is None
                and len(cw & v31.content_words(v3._clean(q.question))) >= 2
            ]
            if not answerable or not unanswerable:
                continue

            yes = None
            for q in answerable:
                answer = v3._clean(q.answer or "").strip(" .;,:")
                if not answer or len(answer) > 180:
                    continue
                hits = [
                    i for i, s in enumerate(sentences) if answer.lower() in s.lower()
                ]
                at = [i for i in hits if spans[i][0] <= q.answer_start < spans[i][1]]
                if not at and len(hits) != 1:
                    continue
                core = sentences[(at or hits)[0]]
                if not 30 <= len(core) <= 240 or core.endswith(("?", "!", ":")):
                    continue
                prefix = "Según el contexto" if lang == "es" else "Based on the context"
                record = make(
                    p, q, context, f"{prefix}: {core.rstrip('.')}.", answerable=True
                )
                if fits(record) and not leaked(record):
                    yes = (q, record)
                    break
            if yes is None:
                continue

            no = None
            for q in unanswerable:
                if v3.match_key(v3._clean(q.question)) == v3.match_key(
                    v3._clean(yes[0].question)
                ):
                    continue
                record = make(p, q, context, v31.REFUSALS[lang], answerable=False)
                if fits(record) and not leaked(record):
                    no = (q, record)
                    break
            if no is None:
                continue
            detected, score = detect_document_language(context, snippet_chars=300)
            if detected != lang or score < 0.75:
                continue
            pool.append(
                {
                    "passage": p,
                    "context": context,
                    "yes": yes[1],
                    "no": no[1],
                    "no_qa": no[0],
                    "no_words": v31.content_words(v3._clean(no[0].question)),
                }
            )
            used_ids.update(p.ids)
            used_sentences.update(keys)
            used_questions.update(
                v3.match_key(v3._clean(q.question)) for q in (yes[0], no[0])
            )

    print("Revisando cruces con validación y test del preentrenamiento...")
    flat_candidates = [c for lang in ("es", "en") for c in candidates[lang]]
    # También se excluyen los pasajes completos que coincidan con datos de preentrenamiento.
    full_checks = []
    for c in flat_candidates:
        full_checks.append(
            {
                "messages": [
                    c["yes"]["messages"][1],
                    c["yes"]["messages"][2],
                    c["no"]["messages"][1],
                ]
            }
        )
    overlaps = v3.pretrain_overlaps(
        full_checks, v3.pretrain_texts(repo / v3.PRETRAIN_DIR, tokenizer)
    )
    clean_ids = {
        id(c) for c, hit in zip(flat_candidates, overlaps, strict=True) if not hit
    }

    variant_a = list(base)
    variant_b = list(base)
    summary: dict[str, Any] = {}

    for source in SOURCES:
        lang = v3.SOURCE_LANGUAGE[source]
        pool = [c for c in candidates[lang] if id(c) in clean_ids]
        selected = pair_control(pool, PAIRS_PER_LANGUAGE, rng, v3)
        control_shared = 0
        same_shared = 0

        for j, (c, other) in enumerate(selected):
            a_no = make(
                c["passage"],
                c["no_qa"],
                other["context"],
                v31.REFUSALS[lang],
                answerable=False,
            )
            b_no = c["no"]
            if not fits(a_no) or leaked(a_no):
                raise RuntimeError(
                    "Un ejemplo de control no pasó la revisión; no se escribió nada."
                )
            if c["passage"].source != other["passage"].source:
                raise RuntimeError("Idiomas distintos en el control.")
            control_shared += len(v31.content_words(other["context"]) & c["no_words"])
            same_shared += len(v31.content_words(c["context"]) & c["no_words"])

            ai = slots[lang]["abstention"][j]
            ri = slots[lang]["reading"][j]
            variant_a[ai] = dump(a_no)
            variant_b[ai] = dump(b_no)
            variant_a[ri] = variant_b[ri] = dump(c["yes"])

        summary[lang] = {
            "pairs": len(selected),
            "mean_shared_words_unanswerable_A": round(
                control_shared / len(selected), 3
            ),
            "mean_shared_words_unanswerable_B": round(same_shared / len(selected), 3),
        }

    changed_slots = {i for lang in slots for i in slots[lang]["abstention"]}
    if not (
        len(variant_a) == len(variant_b) == previous.SAMPLE_SIZE
        and all(
            (a != b) if i in changed_slots else (a == b)
            for i, (a, b) in enumerate(zip(variant_a, variant_b, strict=True))
        )
    ):
        raise RuntimeError(
            "A y B no difieren solo en los contextos de abstención previstos."
        )

    # El cruce final cubre también las combinaciones nuevas de A.
    final_a = [json.loads(variant_a[i]) for i in sorted(changed_slots)]
    print("Revisando los ejemplos de control...")
    if any(
        v3.pretrain_overlaps(
            final_a, v3.pretrain_texts(repo / v3.PRETRAIN_DIR, tokenizer)
        )
    ):
        raise RuntimeError(
            "Un ejemplo de control coincide con validación o test del preentrenamiento."
        )

    files: dict[str, str] = {
        "A/train.jsonl": "\n".join(variant_a) + "\n",
        "B/train.jsonl": "\n".join(variant_b) + "\n",
    }
    for variant in ("A", "B"):
        for name in ("val_es", "val_en"):
            files[f"{variant}/{name}.jsonl"] = (
                (source_dir / f"{name}.jsonl").read_bytes().decode("utf-8")
            )

    langs = [
        dict(Counter(json.loads(line)["language"] for line in variant))
        for variant in (base, variant_a, variant_b)
    ]
    if not langs[0] == langs[1] == langs[2]:
        raise RuntimeError("Cambió la distribución por idioma.")

    sums = []
    for name, content in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        path.write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "ciryn-probe-pares",
                "id": "owensang/ciryn-probe-pares",
                "licenses": [{"name": "other"}],
            }
        ),
        encoding="utf-8",
    )
    report = {
        "experiment": "EXP-20-SFT-PROBE-PARES",
        "seed": SEED,
        "examples_per_variant": len(base),
        "by_language": summary,
        "blind_suite_check": "pendiente del custodio",
    }
    (out / "probe_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n".join(sums))


def pair_control(
    pool: list[dict[str, Any]], count: int, rng: random.Random, v3: Any
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Asigna a cada pregunta el contexto de otro par, usando cada contexto una sola vez."""
    import prepare_sft_v3_1 as v31

    def compatible(c: dict[str, Any], other: dict[str, Any]) -> bool:
        return (
            c is not other
            and c["no_words"].isdisjoint(v31.content_words(other["context"]))
            and v3.context_keys(c["context"]).isdisjoint(
                v3.context_keys(other["context"])
            )
        )

    for _ in range(30):
        available = list(pool)
        rng.shuffle(available)
        cycle = [available.pop()] if available else []
        while available and len(cycle) < count:
            # Pregunta actual -> contexto siguiente.
            found = next(
                (
                    i
                    for i in range(len(available) - 1, -1, -1)
                    if compatible(cycle[-1], available[i])
                ),
                None,
            )
            if found is None:
                break
            cycle.append(available.pop(found))
        if len(cycle) != count:
            continue
        if compatible(cycle[-1], cycle[0]):
            pairs = [(cycle[i], cycle[(i + 1) % count]) for i in range(count)]
            rng.shuffle(pairs)
            return pairs

        # Cambia el último por una reserva que cierre el ciclo.
        for replacement in available:
            if compatible(cycle[-2], replacement) and compatible(replacement, cycle[0]):
                cycle[-1] = replacement
                pairs = [(cycle[i], cycle[(i + 1) % count]) for i in range(count)]
                rng.shuffle(pairs)
                return pairs

        # O cambia el primero.
        for replacement in available:
            if compatible(cycle[-1], replacement) and compatible(replacement, cycle[1]):
                cycle[0] = replacement
                pairs = [(cycle[i], cycle[(i + 1) % count]) for i in range(count)]
                rng.shuffle(pairs)
                return pairs

    raise RuntimeError(
        "No se pudieron construir los pares de control; no se escribió nada."
    )


if __name__ == "__main__":
    main()
