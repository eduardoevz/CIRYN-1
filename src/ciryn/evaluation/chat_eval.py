"""Evaluador conversacional sobre `CIRYN-Eval-Chat-v1` (80 prompts, 8 categorías, ES/EN)."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ciryn.evaluation.generation_metrics import generate_text
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer


def _strip_accents_lower(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def load_chat_eval_suite(yaml_path: Path) -> dict[str, Any]:
    """Carga y valida la suite fija `CIRYN-Eval-Chat-v1`."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Suite chat_eval no encontrada: {yaml_path}")
    data: dict[str, Any] = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("prompts"):
        raise ValueError(f"Formato inválido en {yaml_path}")
    return data


def _aggregate_chat_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = float(len(rows))
    kw_rows = [r for r in rows if r.get("has_keyword_check")]
    return {
        "count": len(rows),
        "im_end_closure_rate": round(sum(1 for r in rows if r["stopped_by_im_end"]) / n, 4),
        "language_match_rate": round(sum(1 for r in rows if r["language_matches"]) / n, 4),
        "non_empty_rate": round(sum(1 for r in rows if r["non_empty"]) / n, 4),
        "keyword_hit_rate": (
            round(
                sum(1 for r in kw_rows if r["keyword_hit"]) / float(len(kw_rows)),
                4,
            )
            if kw_rows
            else None
        ),
        "mean_generated_tokens": round(sum(int(r["generated_tokens"]) for r in rows) / n, 2),
        "mean_rep_2": round(sum(float(r["rep_2"]) for r in rows) / n, 4),
        "mean_rep_3": round(sum(float(r["rep_3"]) for r in rows) / n, 4),
        "mean_rep_4": round(sum(float(r["rep_4"]) for r in rows) / n, 4),
        "mean_distinct_1": round(sum(float(r["distinct_1"]) for r in rows) / n, 4),
        "mean_distinct_2": round(sum(float(r["distinct_2"]) for r in rows) / n, 4),
        "mean_tokens_per_sec": round(sum(float(r["tokens_per_sec"]) for r in rows) / n, 2),
    }


def evaluate_chat_suite(
    model: CIRYNTransformer,
    tokenizer: CIRYNTokenizer,
    suite: Mapping[str, Any],
    *,
    model_label: str,
) -> dict[str, Any]:
    """Ejecuta todos los prompts de `CIRYN-Eval-Chat-v1` sin filtrar muestras."""
    dec = suite["decoding"]
    sys_es = str(suite["system_prompt_es"])
    sys_en = str(suite["system_prompt_en"])
    max_new = int(dec["max_new_tokens"])
    temp = float(dec["temperature"])
    top_k = int(dec["top_k"])
    top_p = float(dec["top_p"])
    rep_pen = float(dec["repetition_penalty"])
    base_seed = int(dec["seed"])

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        category = str(item["category"])
        expected_lang = str(item["expected_lang"]).lower()
        # En cambio de idioma, usar system prompt del idioma del primer mensaje del usuario
        if category == "language_switch":
            sys_prompt = sys_es if "es_to_en" in pid else sys_en
        else:
            sys_prompt = sys_es if expected_lang == "es" else sys_en

        full_msgs = [{"role": "system", "content": sys_prompt}, *item["messages"]]
        prompt_text = tokenizer.format_chat(full_msgs, add_generation_prompt=True)

        sample, gen_ids = generate_text(
            model,
            tokenizer,
            prompt_text,
            expected_lang=expected_lang,
            regime="chat_eval_v1",
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=rep_pen,
            seed=base_seed + idx,
            use_cache=True,
        )
        stopped_by_im_end = bool(gen_ids and gen_ids[-1] == tokenizer.im_end_id)
        clean_reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        expected_kws: list[str] = [str(k) for k in item.get("expected_keywords", [])]
        has_kw = len(expected_kws) > 0
        norm_reply = _strip_accents_lower(clean_reply)
        kw_hit = (
            any(_strip_accents_lower(kw) in norm_reply for kw in expected_kws) if has_kw else None
        )

        # Para respuestas muy cortas (ej. "Positivo.", "Neutral.") detectar idioma o fallback
        lang_ok = sample.language_matches
        if not lang_ok and len(clean_reply) < 20 and clean_reply:
            # Palabras muy breves en clasificación pueden ser ambiguas para fastText
            if expected_lang == "es" and norm_reply.rstrip(".") in {
                "positivo",
                "negativo",
                "neutral",
            }:
                lang_ok = True
            elif expected_lang == "en" and norm_reply.rstrip(".") in {
                "positive",
                "negative",
                "neutral",
            }:
                lang_ok = True

        results.append(
            {
                "id": pid,
                "category": category,
                "expected_lang": expected_lang,
                "last_user_message": str(item["messages"][-1]["content"]),
                "reply": clean_reply,
                "raw_continuation": sample.continuation,
                "prompt_tokens": sample.prompt_tokens,
                "generated_tokens": sample.generated_tokens,
                "stopped_by_im_end": stopped_by_im_end,
                "stopped_by_eos": sample.stopped_by_eos,
                "non_empty": len(clean_reply) > 0,
                "detected_lang": sample.detected_lang,
                "detected_lang_score": sample.detected_lang_score,
                "language_matches": lang_ok,
                "has_keyword_check": has_kw,
                "expected_keywords": expected_kws,
                "keyword_hit": kw_hit,
                "rep_2": sample.rep_2,
                "rep_3": sample.rep_3,
                "rep_4": sample.rep_4,
                "distinct_1": sample.distinct_1,
                "distinct_2": sample.distinct_2,
                "tokens_per_sec": sample.tokens_per_sec,
            }
        )

    categories = sorted({r["category"] for r in results})
    by_category = {
        cat: _aggregate_chat_rows([r for r in results if r["category"] == cat])
        for cat in categories
    }
    by_lang = {
        "es": _aggregate_chat_rows([r for r in results if r["expected_lang"] == "es"]),
        "en": _aggregate_chat_rows([r for r in results if r["expected_lang"] == "en"]),
    }

    return {
        "model_label": model_label,
        "suite_version": suite.get("version", "1.0.0"),
        "decoding": dec,
        "overall": _aggregate_chat_rows(results),
        "by_language": by_lang,
        "by_category": by_category,
        "results": results,
    }
