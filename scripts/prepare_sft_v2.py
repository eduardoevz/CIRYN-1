"""Construcción auditable del corpus `sft_v2` (extractivo + abstención + switch, Fase 14)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from datasets import load_dataset

from ciryn.config import load_project_config
from ciryn.data.cleaning import clean_text
from ciryn.data.language import detect_document_language
from ciryn.data.pii import mask_pii
from ciryn.data.sft_dataset import encode_chat_example
from ciryn.evaluation.factual_eval import normalize_eval_text
from ciryn.inference.chat_manager import format_rag_context_prompt
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.utils import collect_hardware_snapshot, configure_logging

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

ES_EXTRACTIVE_TEMPLATES: tuple[str, ...] = (
    "Según el contexto, {ans}.",
    "De acuerdo con el contexto local, {ans}.",
    "{ans}.",
    "Según el texto proporcionado, {ans}.",
)
EN_EXTRACTIVE_TEMPLATES: tuple[str, ...] = (
    "Based on the context, {ans}.",
    "According to the local context, {ans}.",
    "{ans}.",
    "From the provided text, {ans}.",
)
ES_UNANS_TEMPLATES: tuple[str, ...] = (
    "El contexto proporcionado no contiene esa información y prefiero no inventarla.",
    "No lo sé: el contexto local no menciona ese dato.",
    "Esa información no aparece en el contexto proporcionado.",
    "El texto proporcionado no especifica esa información, por lo que no puedo confirmarla.",
    "No cuento con ese dato porque el contexto local no lo indica.",
    "El fragmento recibido no menciona esa respuesta y prefiero abstenerme de adivinar.",
)
EN_UNANS_TEMPLATES: tuple[str, ...] = (
    "The provided context does not contain that information, and I prefer not to guess.",
    "I don't know: the local context does not mention that detail.",
    "That information is not provided in the context.",
    "The provided passage does not specify that information, so I cannot confirm it.",
    "I cannot confirm that detail because it does not appear in the local context.",
    "The given excerpt does not mention that answer, so I prefer not to invent it.",
)

IDENTITY_REPEAT_V2: dict[str, int] = {
    "identity": 12,
    "language_switch": 6,
    "context_memory": 10,
    "multi_turn": 6,
    "ambiguous": 4,
    "nonsense": 4,
    "simple_instructions": 4,
    "simple_qa": 4,
}


def _norm_user_hash(messages: list[dict[str, str]]) -> str:
    parts = [
        normalize_eval_text(str(m["content"])) for m in messages if str(m["role"]).lower() == "user"
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return compute_file_sha256(path)


def _word_ngrams(text: str, *, n: int = 13, stride: int = 3) -> set[tuple[str, ...]]:
    words = normalize_eval_text(text).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(0, len(words) - n + 1, max(1, stride))}


def _extract_focused_window(
    context: str,
    *,
    answer_text: str | None = None,
    answer_start: int | None = None,
    max_chars: int = 380,
) -> tuple[str, str | None] | None:
    """Recorta un pasaje a 1–2 oraciones centradas y devuelve `(ventana, oracion_clave)`."""
    clean_ctx = " ".join(clean_text(context).split())
    if len(clean_ctx) < 40:
        return None

    sentences = [s.strip() for s in SENT_SPLIT_RE.split(clean_ctx) if s.strip()]
    if not sentences:
        return None

    if not answer_text:
        picked: list[str] = []
        total = 0
        for s in sentences:
            if picked and total + len(s) + 1 > max_chars:
                break
            if not picked and len(s) > max_chars:
                return (s[:max_chars].rsplit(" ", 1)[0].strip(), None)
            picked.append(s)
            total += len(s) + 1
            if len(picked) >= 2:
                break
        res = " ".join(picked).strip()
        return (res, None) if len(res) >= 40 else None

    ans_low = answer_text.lower().strip()
    target_idx = -1
    if answer_start is not None and answer_start >= 0:
        pos = 0
        for i, s in enumerate(sentences):
            end = pos + len(s) + 1
            if pos <= answer_start <= end and ans_low in s.lower():
                target_idx = i
                break
            pos = end
    if target_idx < 0:
        for i, s in enumerate(sentences):
            if ans_low in s.lower():
                target_idx = i
                break
    if target_idx < 0:
        return None

    core = sentences[target_idx]
    if len(core) > max_chars:
        loc = core.lower().find(ans_low)
        start = max(0, loc - max_chars // 3)
        end = min(len(core), start + max_chars)
        snippet = core[start:end].strip()
        return (snippet, snippet) if ans_low in snippet.lower() else None

    window = [core]
    if target_idx - 1 >= 0 and len(sentences[target_idx - 1]) + len(core) + 1 <= max_chars:
        window.insert(0, sentences[target_idx - 1])
    elif target_idx + 1 < len(sentences):
        cand = " ".join([*window, sentences[target_idx + 1]])
        if len(cand) <= max_chars:
            window.append(sentences[target_idx + 1])

    out = " ".join(window).strip()
    if ans_low not in out.lower():
        return None
    return (out, core)


def _clean_and_build_qa(
    *,
    rid: str,
    source: str,
    license_name: str,
    language: Literal["es", "en"],
    category: str,
    context: str,
    question: str,
    answer_text: str | None,
    answer_start: int | None,
    idx: int,
    sys_es: str,
    sys_en: str,
    tokenizer: CIRYNTokenizer,
    blocked_texts: set[str],
    blocked_ngrams: set[tuple[str, ...]],
    max_seq_len: int,
    max_supervised_tokens: int,
    polish_mode: bool = False,
) -> dict[str, Any] | None:
    q_clean = " ".join(clean_text(question).split())
    if len(q_clean) < 10 or len(q_clean) > 260:
        return None

    ans_clean: str | None = None
    if answer_text is not None:
        ans_clean = " ".join(clean_text(answer_text).split()).strip(" .;,:")
        if not ans_clean or len(ans_clean) > 180:
            return None

    extracted = _extract_focused_window(
        context,
        answer_text=ans_clean,
        answer_start=answer_start,
        max_chars=300 if polish_mode else 380,
    )
    if extracted is None:
        return None
    window, core_sent = extracted

    window_masked, pii_ctx = mask_pii(window)
    q_masked, pii_q = mask_pii(q_clean)
    if sum(pii_ctx.values()) + sum(pii_q.values()) > 3:
        return None
    if ans_clean and ans_clean.lower() not in window_masked.lower():
        return None

    # Verificar idioma del contexto
    det_lang, det_score = detect_document_language(window_masked, snippet_chars=300)
    if det_lang != language or det_score < 0.75:
        return None

    # Descontaminación exacta y 13-gramas frente a suites de evaluación y held-out
    q_norm = normalize_eval_text(q_masked)
    ctx_norm = normalize_eval_text(window_masked)
    if q_norm in blocked_texts or ctx_norm in blocked_texts:
        return None
    if blocked_ngrams:
        for ng in _word_ngrams(window_masked, n=13, stride=3):
            if ng in blocked_ngrams:
                return None

    if ans_clean is not None:
        if polish_mode:
            # En pulido Stage-2: 100% copia anclada a la oración completa con señal fija
            # ("Según el contexto: ..." / "Based on the context: ...") para maximizar
            # fidelidad de cabezas de inducción en 10.62M sin cortes prematuros.
            if (
                core_sent is None
                or len(core_sent) > 240
                or ans_clean.lower() not in core_sent.lower()
            ):
                return None
            core_masked, _ = mask_pii(core_sent)
            body = core_masked.strip().rstrip(".")
            reply = (
                f"Según el contexto: {body}."
                if language == "es"
                else f"Based on the context: {body}."
            )
        else:
            tmpl = (
                ES_EXTRACTIVE_TEMPLATES[idx % len(ES_EXTRACTIVE_TEMPLATES)]
                if language == "es"
                else EN_EXTRACTIVE_TEMPLATES[idx % len(EN_EXTRACTIVE_TEMPLATES)]
            )
            use_sentence = (
                idx % 4 != 0
                and core_sent is not None
                and len(core_sent) <= 240
                and ans_clean.lower() in core_sent.lower()
            )
            if use_sentence and core_sent is not None:
                core_masked, _ = mask_pii(core_sent)
                body = core_masked.strip().rstrip(".")
            else:
                body = ans_clean
            reply = tmpl.format(ans=body)
    else:
        reply = (
            ES_UNANS_TEMPLATES[idx % len(ES_UNANS_TEMPLATES)]
            if language == "es"
            else EN_UNANS_TEMPLATES[idx % len(EN_UNANS_TEMPLATES)]
        )

    user_msg = format_rag_context_prompt(q_masked, window_masked, language=language)
    sys_msg = sys_es if language == "es" else sys_en
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": reply},
    ]
    enc = encode_chat_example(
        messages,
        tokenizer,
        max_seq_len=max_seq_len,
        language=language,
        source=source,
        min_supervised_tokens=2,
    )
    if enc is None or enc.num_supervised_tokens > max_supervised_tokens:
        return None

    return {
        "id": rid,
        "source": source,
        "license": license_name,
        "language": language,
        "category": category,
        "messages": messages,
        "total_tokens": len(enc.input_ids),
        "supervised_tokens": enc.num_supervised_tokens,
    }


def _collect_squad_es_v2(
    *,
    ans_target: int,
    unans_target: int,
    **common: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = load_dataset("CarPeAs/squad-es-v2-1-filtrado", split="train", streaming=True)
    ans_rows: list[dict[str, Any]] = []
    unans_rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    idx = 0
    for doc in ds:
        for para in doc.get("paragraphs", []):
            ctx = str(para.get("context", ""))
            for qa in para.get("qas", []):
                q = str(qa.get("question", ""))
                qn = normalize_eval_text(q)
                if qn in seen_q:
                    continue
                is_imp = bool(qa.get("is_impossible")) or not qa.get("answers")
                if is_imp and len(unans_rows) >= unans_target:
                    continue
                if (not is_imp) and len(ans_rows) >= ans_target:
                    continue
                idx += 1
                if is_imp:
                    rec = _clean_and_build_qa(
                        rid=f"squad_es_unans_{idx:05d}",
                        source="squad_es_v2",
                        license_name="CC BY 4.0",
                        language="es",
                        category="abstention_contextual",
                        context=ctx,
                        question=q,
                        answer_text=None,
                        answer_start=None,
                        idx=idx,
                        **common,
                    )
                    if rec is not None:
                        seen_q.add(qn)
                        unans_rows.append(rec)
                else:
                    first = qa["answers"][0]
                    rec = _clean_and_build_qa(
                        rid=f"squad_es_ans_{idx:05d}",
                        source="squad_es_v2",
                        license_name="CC BY 4.0",
                        language="es",
                        category="extractive_qa",
                        context=ctx,
                        question=q,
                        answer_text=str(first["text"]),
                        answer_start=int(first.get("answer_start", -1)),
                        idx=idx,
                        **common,
                    )
                    if rec is not None:
                        seen_q.add(qn)
                        ans_rows.append(rec)
                if len(ans_rows) >= ans_target and len(unans_rows) >= unans_target:
                    return ans_rows, unans_rows
    return ans_rows, unans_rows


def _collect_squad_en_v2(
    *,
    ans_target: int,
    unans_target: int,
    **common: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    ans_rows: list[dict[str, Any]] = []
    unans_rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    idx = 0
    for row in ds:
        q = str(row.get("question", ""))
        qn = normalize_eval_text(q)
        if qn in seen_q:
            continue
        ans_obj = row.get("answers") or {}
        texts = ans_obj.get("text") or []
        starts = ans_obj.get("answer_start") or []
        is_imp = len(texts) == 0
        if is_imp and len(unans_rows) >= unans_target:
            continue
        if (not is_imp) and len(ans_rows) >= ans_target:
            continue
        idx += 1
        rec = _clean_and_build_qa(
            rid=f"squad_en_{'unans' if is_imp else 'ans'}_{idx:05d}",
            source="squad_v2_en",
            license_name="CC BY-SA 4.0",
            language="en",
            category="abstention_contextual" if is_imp else "extractive_qa",
            context=str(row.get("context", "")),
            question=q,
            answer_text=None if is_imp else str(texts[0]),
            answer_start=None if is_imp else (int(starts[0]) if starts else -1),
            idx=idx,
            **common,
        )
        if rec is not None:
            seen_q.add(qn)
            if is_imp:
                unans_rows.append(rec)
            else:
                ans_rows.append(rec)
        if len(ans_rows) >= ans_target and len(unans_rows) >= unans_target:
            break
    return ans_rows, unans_rows


def _collect_mlqa_es(*, target: int, **common: Any) -> list[dict[str, Any]]:
    ds = load_dataset("AdaMLLab/mlqa_repaired", "mlqa.es.es", split="test", streaming=True)
    rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for idx, row in enumerate(ds, 1):
        q = str(row.get("question", ""))
        qn = normalize_eval_text(q)
        if qn in seen_q:
            continue
        texts = row.get("answers.text") or []
        starts = row.get("answers.answer_start") or []
        if not texts:
            continue
        rec = _clean_and_build_qa(
            rid=f"mlqa_es_{idx:05d}",
            source="mlqa_es",
            license_name="CC BY-SA 3.0",
            language="es",
            category="extractive_qa",
            context=str(row.get("context", "")),
            question=q,
            answer_text=str(texts[0]),
            answer_start=int(starts[0]) if starts else -1,
            idx=idx,
            **common,
        )
        if rec is not None:
            seen_q.add(qn)
            rows.append(rec)
            if len(rows) >= target:
                break
    return rows


def _collect_xquad(
    *,
    language: Literal["es", "en"],
    target: int,
    **common: Any,
) -> list[dict[str, Any]]:
    cfg_name = f"xquad.{language}"
    ds = load_dataset("google/xquad", cfg_name, split="validation", streaming=True)
    rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for idx, row in enumerate(ds, 1):
        q = str(row.get("question", ""))
        qn = normalize_eval_text(q)
        if qn in seen_q:
            continue
        ans_obj = row.get("answers") or {}
        texts = ans_obj.get("text") or []
        starts = ans_obj.get("answer_start") or []
        if not texts:
            continue
        rec = _clean_and_build_qa(
            rid=f"xquad_{language}_{idx:05d}",
            source=f"xquad_{language}",
            license_name="CC BY-SA 4.0",
            language=language,
            category="extractive_qa",
            context=str(row.get("context", "")),
            question=q,
            answer_text=str(texts[0]),
            answer_start=int(starts[0]) if starts else -1,
            idx=idx,
            **common,
        )
        if rec is not None:
            seen_q.add(qn)
            rows.append(rec)
            if len(rows) >= target:
                break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construye corpus auditable `data/sft/v2` (Fase 14 - ADR-008)."
    )
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_small_v2.yaml"))
    parser.add_argument("--source-sft-dir", type=Path, default=Path("data/sft/v1_stage2"))
    parser.add_argument(
        "--factual-eval", type=Path, default=Path("configs/eval/factual_rag_eval_v1.yaml")
    )
    parser.add_argument(
        "--abstention-curated", type=Path, default=Path("data_curated/ciryn_abstention_es_en.jsonl")
    )
    parser.add_argument(
        "--basics-curated",
        type=Path,
        default=Path("data_curated/ciryn_basics_and_switch_es_en.jsonl"),
    )
    parser.add_argument("--experiment-id", type=str, default="EXP-14-SFT-DATA-001")
    parser.add_argument("--max-supervised-tokens", type=int, default=96)
    parser.add_argument("--profile", choices=("full", "polish"), default="full")
    parser.add_argument("--seed", type=int, default=1442)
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
    sft_cfg = cfg.sft
    logger = configure_logging(
        name="ciryn.prepare_sft_v2",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )
    rng = random.Random(args.seed)

    tokenizer = CIRYNTokenizer.from_dir(
        (repo / sft_cfg.tokenizer_dir).resolve(), verify_checksum=True
    )

    src_dir = (repo / args.source_sft_dir).resolve()
    out_dir = (repo / sft_cfg.sft_data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Índices estrictos de bloqueo (chat_eval_v1 + factual_rag_eval_v1 + val/test congelados)
    chat_eval = yaml.safe_load((repo / sft_cfg.chat_eval_config).read_text(encoding="utf-8"))
    factual_eval = yaml.safe_load((repo / args.factual_eval).read_text(encoding="utf-8"))

    blocked_eval_texts: set[str] = set()
    blocked_ngrams: set[tuple[str, ...]] = set()
    for item in chat_eval["prompts"]:
        for m in item["messages"]:
            if str(m["role"]).lower() == "user":
                txt = str(m["content"])
                blocked_eval_texts.add(normalize_eval_text(txt))
                blocked_ngrams.update(_word_ngrams(txt, n=13, stride=2))
    for item in factual_eval["prompts"]:
        q_txt = str(item["question"])
        blocked_eval_texts.add(normalize_eval_text(q_txt))
        if item.get("context"):
            c_txt = str(item["context"])
            blocked_eval_texts.add(normalize_eval_text(c_txt))
            blocked_ngrams.update(_word_ngrams(c_txt, n=13, stride=2))

    val_es_base = _load_jsonl(src_dir / "val_es.jsonl")
    val_en_base = _load_jsonl(src_dir / "val_en.jsonl")
    test_base = _load_jsonl(src_dir / "test.jsonl")
    heldout_hashes: set[str] = {
        _norm_user_hash(r["messages"]) for r in (val_es_base + val_en_base + test_base)
    }
    for r in val_es_base + val_en_base + test_base:
        for m in r["messages"]:
            if str(m["role"]).lower() == "user":
                blocked_eval_texts.add(normalize_eval_text(str(m["content"])))

    logger.info(
        "Índices anti-fuga cargados | blocked_texts=%d | blocked_13grams=%d | heldout_hashes=%d",
        len(blocked_eval_texts),
        len(blocked_ngrams),
        len(heldout_hashes),
    )

    polish = args.profile == "polish"
    common_qa = {
        "sys_es": sft_cfg.system_prompt_es,
        "sys_en": sft_cfg.system_prompt_en,
        "tokenizer": tokenizer,
        "blocked_texts": blocked_eval_texts,
        "blocked_ngrams": blocked_ngrams,
        "max_seq_len": sft_cfg.seq_len,
        "max_supervised_tokens": args.max_supervised_tokens,
        "polish_mode": polish,
    }

    # 2. Ingerir QA extractivo + no respondible en Parquet (incluyendo reserva 200+200 para val)
    logger.info("Ingiriendo SQuAD-ES v2 (CC BY 4.0)...")
    sq_es_ans, sq_es_unans = _collect_squad_es_v2(
        ans_target=880 if polish else 1280,
        unans_target=300 if polish else 675,
        **common_qa,
    )
    logger.info("  -> squad_es_v2: ans=%d | unans=%d", len(sq_es_ans), len(sq_es_unans))

    logger.info("Ingiriendo MLQA ES (CC BY-SA 3.0) y XQuAD ES/EN (CC BY-SA 4.0)...")
    mlqa_es = _collect_mlqa_es(target=385 if polish else 585, **common_qa)
    xquad_es = _collect_xquad(language="es", target=285 if polish else 435, **common_qa)
    xquad_en = _collect_xquad(language="en", target=285 if polish else 435, **common_qa)
    logger.info(
        "  -> mlqa_es=%d | xquad_es=%d | xquad_en=%d", len(mlqa_es), len(xquad_es), len(xquad_en)
    )

    logger.info("Ingiriendo SQuAD v2 EN (CC BY-SA 4.0)...")
    sq_en_ans, sq_en_unans = _collect_squad_en_v2(
        ans_target=1065 if polish else 1515,
        unans_target=270 if polish else 575,
        **common_qa,
    )
    logger.info("  -> squad_v2_en: ans=%d | unans=%d", len(sq_en_ans), len(sq_en_unans))

    # Separar held-out frescos balanceados 50/50 para val_es (200+200) y val_en (200+200)
    rng.shuffle(sq_es_ans)
    rng.shuffle(sq_es_unans)
    rng.shuffle(mlqa_es)
    rng.shuffle(xquad_es)
    rng.shuffle(sq_en_ans)
    rng.shuffle(sq_en_unans)
    rng.shuffle(xquad_en)

    val_es_extra = sq_es_ans[:80] + mlqa_es[:35] + xquad_es[:35] + sq_es_unans[:50]
    val_en_extra = sq_en_ans[:115] + xquad_en[:35] + sq_en_unans[:50]

    train_qa_es = sq_es_ans[80:] + mlqa_es[35:] + xquad_es[35:]
    train_unans_es = sq_es_unans[50:]
    train_qa_en = sq_en_ans[115:] + xquad_en[35:]
    train_unans_en = sq_en_unans[50:]

    val_es_base_sub = list(val_es_base)
    val_en_base_sub = list(val_en_base)
    rng.shuffle(val_es_base_sub)
    rng.shuffle(val_en_base_sub)
    val_es_full = val_es_base_sub[:200] + val_es_extra
    val_en_full = val_en_base_sub[:200] + val_en_extra
    for r in val_es_extra + val_en_extra:
        heldout_hashes.add(_norm_user_hash(r["messages"]))

    # 3. Núcleo conversacional conciso de sft_v1_stage2 (36 % aprox.)
    stage2_train = _load_jsonl(src_dir / "train.jsonl")
    ext_es_pool: list[dict[str, Any]] = []
    ext_en_pool: list[dict[str, Any]] = []
    identity_unique: dict[str, dict[str, Any]] = {}
    skipped_stage2_eval_overlap = 0

    for rec in stage2_train:
        h = _norm_user_hash(rec["messages"])
        if h in heldout_hashes:
            continue
        if any(
            normalize_eval_text(str(m["content"])) in blocked_eval_texts
            for m in rec["messages"]
            if str(m["role"]).lower() == "user"
        ):
            skipped_stage2_eval_overlap += 1
            continue
        if rec.get("source") == "ciryn_identity_curated":
            identity_unique[str(rec.get("id") or h)] = rec
        else:
            if int(rec.get("supervised_tokens", 999)) > args.max_supervised_tokens:
                continue
            if rec.get("language") == "es":
                ext_es_pool.append(rec)
            elif rec.get("language") == "en":
                ext_en_pool.append(rec)

    rng.shuffle(ext_es_pool)
    rng.shuffle(ext_en_pool)
    conv_ext_es = ext_es_pool[: 450 if polish else 2000]
    conv_ext_en = ext_en_pool[: 400 if polish else 1600]

    conv_identity: list[dict[str, Any]] = []
    for rec in identity_unique.values():
        cat = str(rec.get("category", "simple_qa"))
        base_rep = IDENTITY_REPEAT_V2.get(cat, 2)
        rep = max(2, round(base_rep * 0.7)) if polish else base_rep
        for _ in range(rep):
            conv_identity.append(copy.deepcopy(rec))

    # 4. Micro-corpus propios curados de Fase 14 (abstención calibrada, básicos, switch, extractivo)
    cur_abs_raw = _load_jsonl((repo / args.abstention_curated).resolve())
    cur_bas_raw = _load_jsonl((repo / args.basics_curated).resolve())

    curated_abstention: list[dict[str, Any]] = []
    open_es_added = open_en_added = 0
    for rec in cur_abs_raw:
        if rec.get("category") == "abstention_contextual":
            rep_abs = 1 if polish else 2
            for _ in range(rep_abs):
                curated_abstention.append(copy.deepcopy(rec))
        else:
            if polish:
                if rec.get("language") == "es" and open_es_added >= 45:
                    continue
                if rec.get("language") == "en" and open_en_added >= 45:
                    continue
                if rec.get("language") == "es":
                    open_es_added += 1
                else:
                    open_en_added += 1
            curated_abstention.append(copy.deepcopy(rec))

    curated_basics_switch_ext: list[dict[str, Any]] = []
    for rec in cur_bas_raw:
        cat = str(rec.get("category", ""))
        if cat == "language_switch":
            for _ in range(3 if polish else 5):
                curated_basics_switch_ext.append(copy.deepcopy(rec))
        elif cat == "extractive_synthetic":
            for _ in range(3 if polish else 4):
                item = copy.deepcopy(rec)
                if polish:
                    # Alinear también extractivos sintéticos a la señal fija "Según el contexto:"
                    txt = str(item["messages"][2]["content"])
                    for old, new in (
                        ("Según el contexto, ", "Según el contexto: "),
                        ("Based on the context, ", "Based on the context: "),
                        ("According to the context, ", "Based on the context: "),
                    ):
                        if txt.startswith(old):
                            txt = new + txt[len(old) :]
                            break
                    else:
                        prefix = (
                            "Según el contexto: "
                            if item.get("language") == "es"
                            else "Based on the context: "
                        )
                        txt = prefix + txt
                    item["messages"][2]["content"] = txt
                curated_basics_switch_ext.append(item)
        else:
            # basic_facts x1 para enseñar concisión sin sesgar priors de capitales
            curated_basics_switch_ext.append(copy.deepcopy(rec))

    train_all = (
        conv_ext_es
        + conv_ext_en
        + conv_identity
        + train_qa_es
        + train_qa_en
        + train_unans_es
        + train_unans_en
        + curated_abstention
        + curated_basics_switch_ext
    )

    # 5. Verificación estricta final de CERO fuga contra chat_eval, factual_eval y heldout
    for rec in train_all:
        h = _norm_user_hash(rec["messages"])
        assert h not in heldout_hashes, f"Fuga detectada con val/test en {rec.get('id')}"
        for m in rec["messages"]:
            if str(m["role"]).lower() == "user":
                u_norm = normalize_eval_text(str(m["content"]))
                assert u_norm not in blocked_eval_texts, f"Fuga con suite eval en {rec.get('id')}"

    rng.shuffle(train_all)

    # Copiar test.jsonl byte-idéntico y escribir splits congelados de sft_v2
    shutil.copy2(src_dir / "test.jsonl", out_dir / "test.jsonl")
    checksums = {
        "train.jsonl": _write_jsonl(out_dir / "train.jsonl", train_all),
        "val_es.jsonl": _write_jsonl(out_dir / "val_es.jsonl", val_es_full),
        "val_en.jsonl": _write_jsonl(out_dir / "val_en.jsonl", val_en_full),
        "test.jsonl": compute_file_sha256(out_dir / "test.jsonl"),
    }

    es_n = sum(1 for r in train_all if r["language"] == "es")
    en_n = sum(1 for r in train_all if r["language"] == "en")
    abs_n = sum(1 for r in train_all if "abstention" in str(r.get("category", "")))
    ext_n = sum(1 for r in train_all if "extractive" in str(r.get("category", "")))
    sw_n = sum(1 for r in train_all if str(r.get("category", "")) == "language_switch")
    src_counts = Counter(f"{r['source']}_{r['language']}" for r in train_all)
    cat_counts = Counter(str(r.get("category", "conv_general")) for r in train_all)

    manifest: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "seed": args.seed,
        "max_supervised_tokens": args.max_supervised_tokens,
        "sources_licenses": {
            "sft_v1_stage2_core": (
                "Apache 2.0 (OASST2/Aya) + CC BY-SA 3.0 (Dolly-15k) + Proprietary-CIRYN"
            ),
            "squad_es_v2": "CarPeAs/squad-es-v2-1-filtrado (CC BY 4.0)",
            "mlqa_es": "AdaMLLab/mlqa_repaired mlqa.es.es (CC BY-SA 3.0)",
            "xquad_es_en": "google/xquad xquad.es + xquad.en (CC BY-SA 4.0)",
            "squad_v2_en": "rajpurkar/squad_v2 (CC BY-SA 4.0)",
            "ciryn_abstention_curated": (
                "data_curated/ciryn_abstention_es_en.jsonl (Proprietary-CIRYN)"
            ),
            "ciryn_basics_switch_curated": (
                "data_curated/ciryn_basics_and_switch_es_en.jsonl (Proprietary-CIRYN)"
            ),
        },
        "splits": {
            "train": {
                "examples": len(train_all),
                "es_examples": es_n,
                "en_examples": en_n,
                "es_pct": round(100.0 * es_n / len(train_all), 2),
                "en_pct": round(100.0 * en_n / len(train_all), 2),
                "extractive_examples": ext_n,
                "extractive_pct": round(100.0 * ext_n / len(train_all), 2),
                "abstention_examples": abs_n,
                "abstention_pct": round(100.0 * abs_n / len(train_all), 2),
                "language_switch_examples": sw_n,
                "language_switch_pct": round(100.0 * sw_n / len(train_all), 2),
                "by_source_lang": dict(sorted(src_counts.items())),
                "by_category": dict(sorted(cat_counts.items())),
            },
            "val_es": {
                "examples": len(val_es_full),
                "base_v1": min(200, len(val_es_base)),
                "extra_v2": len(val_es_extra),
            },
            "val_en": {
                "examples": len(val_en_full),
                "base_v1": min(200, len(val_en_base)),
                "extra_v2": len(val_en_extra),
            },
            "test": {"examples": len(test_base), "byte_identical_to_v1": True},
        },
        "eval_chat_overlap_verified": 0,
        "eval_factual_overlap_verified": 0,
        "heldout_split_overlap_verified": 0,
        "skipped_stage2_eval_overlap": skipped_stage2_eval_overlap,
        "checksums_sha256": checksums,
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(manifest)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
