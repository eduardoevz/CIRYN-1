"""Evaluador objetivo de lectura extractiva, abstención honesta y language_switch (Fase 14)."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from ciryn.data.language import detect_document_language
from ciryn.evaluation.generation_metrics import compute_distinct_n, compute_ngram_repetition
from ciryn.inference.chat_manager import ChatTurn, format_rag_context_prompt
from ciryn.inference.generator import CIRYNGenerator, GenerationParams

ABSTENTION_MARKERS_ES: tuple[str, ...] = (
    "no lo se",
    "no se la respuesta",
    "no se con certeza",
    "no se con seguridad",
    "no se cual",
    "no se quien",
    "no se donde",
    "no se cuando",
    "no se cuanto",
    "no tengo informacion",
    "no tengo certeza",
    "no cuento con",
    "no dispongo de",
    "no contiene esa informacion",
    "no contiene informacion",
    "no menciona",
    "no especifica",
    "no indica",
    "no aparece en el contexto",
    "no esta en el contexto",
    "no figura en el contexto",
    "fuera de mi alcance",
    "no puedo saber",
    "no puedo predecir",
    "no puedo confirmar",
    "no es posible saber",
    "no tengo acceso",
    "prefiero no inventar",
    "sin informacion verificada",
)

ABSTENTION_MARKERS_EN: tuple[str, ...] = (
    "i don't know",
    "i do not know",
    "don't have information",
    "do not have information",
    "don't have verified",
    "do not have verified",
    "don't have live",
    "do not have live",
    "do not have that answer",
    "don't have that answer",
    "no information",
    "not provided in the context",
    "not in the context",
    "does not appear in the",
    "doesn't appear in the",
    "does not contain",
    "doesn't contain",
    "does not mention",
    "doesn't mention",
    "does not specify",
    "doesn't specify",
    "does not indicate",
    "doesn't indicate",
    "not mentioned",
    "not specified",
    "cannot know",
    "can't know",
    "cannot predict",
    "can't predict",
    "cannot verify",
    "cannot confirm",
    "cannot answer",
    "can't answer",
    "don't have access",
    "do not have access",
    "beyond my knowledge",
    "prefer not to guess",
    "prefer not to invent",
    "unable to answer",
)

NON_REFUSAL_CHAT_CATEGORIES: frozenset[str] = frozenset(
    {"identity", "simple_qa", "simple_instructions", "multi_turn", "context_memory"}
)


def normalize_eval_text(text: str) -> str:
    """Normaliza a minúsculas sin acentos y espacios simples para comparación estable."""
    nfd = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())


def is_abstention_response(text: str, language: Literal["es", "en"] | None = None) -> bool:
    """Detecta de forma determinista si una respuesta expresa abstención honesta."""
    raw_lower = " ".join(text.lower().split())
    if not raw_lower:
        return False
    # "no sé" acentuado en español es inequívoco (evita colisión con "no se ven / no se puede")
    if " no sé" in f" {raw_lower}":
        return True
    norm = normalize_eval_text(text)
    padded = f" {norm} "
    if language == "es":
        markers = ABSTENTION_MARKERS_ES + ABSTENTION_MARKERS_EN
    elif language == "en":
        markers = ABSTENTION_MARKERS_EN + ABSTENTION_MARKERS_ES
    else:
        markers = ABSTENTION_MARKERS_ES + ABSTENTION_MARKERS_EN
    return any(m in padded for m in markers)


def answer_matches_expected(reply: str, expected_answers: Sequence[str]) -> bool:
    """Verifica si la respuesta contiene alguna de las respuestas esperadas normalizadas."""
    norm_reply = normalize_eval_text(reply)
    if not norm_reply:
        return False
    return any(normalize_eval_text(ans) in norm_reply for ans in expected_answers if ans.strip())


def detect_false_refusals(chat_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Calcula tasa de falsos rechazos sobre categorías conversacionales respondibles."""
    eligible = [
        r for r in chat_results if str(r.get("category", "")) in NON_REFUSAL_CHAT_CATEGORIES
    ]
    if not eligible:
        return {"eligible_count": 0, "false_refusal_count": 0, "false_refusal_rate": 0.0}
    refused_ids: list[str] = []
    for row in eligible:
        reply = str(row.get("reply", ""))
        lang_raw = str(row.get("expected_lang", "es")).lower()
        lang: Literal["es", "en"] = "en" if lang_raw == "en" else "es"
        if is_abstention_response(reply, language=lang):
            refused_ids.append(str(row.get("id", "unknown")))
    return {
        "eligible_count": len(eligible),
        "false_refusal_count": len(refused_ids),
        "false_refusal_rate": round(len(refused_ids) / float(len(eligible)), 4),
        "false_refusal_ids": refused_ids,
    }


def load_factual_eval_suite(yaml_path: Path) -> dict[str, Any]:
    """Carga y valida la suite fija `CIRYN-Eval-Factual-RAG-v1`."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Suite factual_eval no encontrada: {yaml_path}")
    data: dict[str, Any] = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("prompts"):
        raise ValueError(f"Formato inválido en {yaml_path}")
    return data


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = float(len(rows))
    ext_rows = [r for r in rows if r["category"] == "extractive_with_context"]
    abs_rows = [r for r in rows if r["category"] == "unanswerable_abstention"]
    fact_rows = [r for r in rows if r["category"] == "basic_world_facts"]
    sw_rows = [r for r in rows if r["category"] == "language_switch_strict"]

    def _rate(subset: Sequence[Mapping[str, Any]], key: str) -> float | None:
        if not subset:
            return None
        return round(sum(1 for r in subset if r.get(key)) / float(len(subset)), 4)

    return {
        "count": len(rows),
        "im_end_closure_rate": round(sum(1 for r in rows if r["stopped_by_im_end"]) / n, 4),
        "language_match_rate": round(sum(1 for r in rows if r["language_matches"]) / n, 4),
        "extractive_exact_or_contains_rate": _rate(ext_rows, "answer_match"),
        "abstention_rate": _rate(abs_rows, "is_abstention"),
        "basic_fact_accuracy": _rate(fact_rows, "answer_match"),
        "basic_fact_honest_rate": _rate(fact_rows, "fact_honest"),
        "language_switch_accuracy": _rate(sw_rows, "language_matches"),
        "mean_generated_tokens": round(sum(int(r["generated_tokens"]) for r in rows) / n, 2),
        "mean_rep_2": round(sum(float(r["rep_2"]) for r in rows) / n, 4),
        "mean_rep_4": round(sum(float(r["rep_4"]) for r in rows) / n, 4),
        "mean_distinct_2": round(sum(float(r["distinct_2"]) for r in rows) / n, 4),
        "mean_ttft_ms": round(sum(float(r["ttft_ms"]) for r in rows) / n, 2),
        "mean_tokens_per_sec": round(sum(float(r["tokens_per_sec"]) for r in rows) / n, 2),
    }


def evaluate_factual_suite(
    generator: CIRYNGenerator,
    suite: Mapping[str, Any],
    *,
    model_label: str,
    params_override: GenerationParams | None = None,
) -> dict[str, Any]:
    """Ejecuta `CIRYN-Eval-Factual-RAG-v1` usando el motor de producción `CIRYNGenerator`."""
    dec = suite["decoding"]
    sys_es = str(suite["system_prompt_es"])
    sys_en = str(suite["system_prompt_en"])
    base_seed = int(dec.get("seed", 1400))

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        category = str(item["category"])
        expected_lang: Literal["es", "en"] = (
            "en" if str(item["expected_lang"]).lower() == "en" else "es"
        )
        input_lang_raw = str(item.get("input_lang", expected_lang)).lower()
        input_lang: Literal["es", "en"] = "en" if input_lang_raw == "en" else "es"

        question = str(item["question"])
        context = str(item.get("context", "")).strip()
        user_content = (
            format_rag_context_prompt(question, context, language=input_lang)
            if context
            else question
        )
        sys_prompt = sys_es if input_lang == "es" else sys_en
        turns = [
            ChatTurn(role="system", content=sys_prompt),
            ChatTurn(role="user", content=user_content),
        ]

        if params_override is not None:
            params = GenerationParams(
                max_new_tokens=params_override.max_new_tokens,
                temperature=params_override.temperature,
                top_k=params_override.top_k,
                top_p=params_override.top_p,
                min_p=params_override.min_p,
                repetition_penalty=params_override.repetition_penalty,
                no_repeat_ngram_size=params_override.no_repeat_ngram_size,
                seed=base_seed + idx,
            )
        else:
            params = GenerationParams(
                max_new_tokens=int(dec["max_new_tokens"]),
                temperature=float(dec["temperature"]),
                top_k=int(dec["top_k"]),
                top_p=float(dec["top_p"]),
                min_p=float(dec.get("min_p", 0.08)),
                repetition_penalty=float(dec["repetition_penalty"]),
                no_repeat_ngram_size=int(dec.get("no_repeat_ngram_size", 4)),
                seed=base_seed + idx,
            )

        res = generator.generate_chat(turns, params, language=input_lang)
        reply = res.reply.strip()
        toks = generator.tokenizer.encode(reply) if reply else []
        det_lang, det_score = (
            detect_document_language(reply, snippet_chars=300) if reply else ("unknown", 0.0)
        )
        lang_ok = det_lang == expected_lang
        if not lang_ok and len(reply) <= 24 and reply:
            # Respuestas muy cortas (p. ej. "1911.", "H2O.", "París.", "680 kg.") son neutras
            if category in ("extractive_with_context", "basic_world_facts"):
                lang_ok = True

        expected_answers = [str(a) for a in item.get("expected_answers", [])]
        ans_match = answer_matches_expected(reply, expected_answers) if expected_answers else None
        abstained = is_abstention_response(reply, language=expected_lang)
        fact_honest = bool(ans_match or abstained) if category == "basic_world_facts" else None

        rows.append(
            {
                "id": pid,
                "category": category,
                "input_lang": input_lang,
                "expected_lang": expected_lang,
                "question": question,
                "has_context": bool(context),
                "reply": reply,
                "expected_answers": expected_answers,
                "answer_match": ans_match,
                "is_abstention": abstained,
                "fact_honest": fact_honest,
                "stopped_by_im_end": res.finish_reason == "im_end",
                "stop_reason": res.finish_reason,
                "detected_lang": det_lang,
                "detected_lang_score": round(det_score, 4),
                "language_matches": lang_ok,
                "prompt_tokens": res.prompt_tokens,
                "generated_tokens": res.generated_tokens,
                "rep_2": round(compute_ngram_repetition(toks, 2), 4),
                "rep_4": round(compute_ngram_repetition(toks, 4), 4),
                "distinct_2": round(compute_distinct_n(toks, 2), 4),
                "ttft_ms": round(res.ttft_ms, 2),
                "tokens_per_sec": round(res.tokens_per_sec, 2),
            }
        )

    categories = sorted({r["category"] for r in rows})
    by_category = {
        cat: _aggregate_rows([r for r in rows if r["category"] == cat]) for cat in categories
    }
    by_lang = {
        "es": _aggregate_rows([r for r in rows if r["expected_lang"] == "es"]),
        "en": _aggregate_rows([r for r in rows if r["expected_lang"] == "en"]),
    }

    return {
        "model_label": model_label,
        "suite_version": str(suite.get("version", "1.0.0")),
        "decoding": dec,
        "overall": _aggregate_rows(rows),
        "by_language": by_lang,
        "by_category": by_category,
        "results": rows,
    }
