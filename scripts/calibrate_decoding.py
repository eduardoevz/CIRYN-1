"""Calibración empírica de decodificación (`min_p`) y caché KV de sistema (Fase 12)."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psutil

from ciryn.config import load_project_config
from ciryn.data.language import detect_document_language
from ciryn.evaluation.chat_eval import load_chat_eval_suite
from ciryn.evaluation.generation_metrics import compute_distinct_n, compute_ngram_repetition
from ciryn.inference import ChatTurn, CIRYNGenerator, GenerationParams, load_inference_bundle
from ciryn.training import ExperimentTracker
from ciryn.utils import configure_logging


@dataclass(frozen=True)
class DecodeProfile:
    name: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 4


PROFILES: tuple[DecodeProfile, ...] = (
    DecodeProfile("baseline_v1_0", temperature=0.70, top_k=40, top_p=0.90, min_p=0.00),
    DecodeProfile("minp_warm_060", temperature=0.60, top_k=30, top_p=0.90, min_p=0.08),
    DecodeProfile("minp_balanced_045", temperature=0.45, top_k=20, top_p=0.85, min_p=0.08),
    DecodeProfile("minp_sober_035", temperature=0.35, top_k=20, top_p=0.85, min_p=0.10),
    DecodeProfile("greedy_ref", temperature=0.00, top_k=0, top_p=1.00, min_p=0.00),
)

CONTROL_PROMPTS: tuple[tuple[str, Literal["es", "en"], str], ...] = (
    ("ctrl_es_01", "es", "¿Cuál es la capital de Francia?"),
    ("ctrl_es_02", "es", "¿Quién creó el modelo CIRYN-1?"),
    ("ctrl_es_03", "es", "Explica en dos frases qué es el agua."),
    ("ctrl_es_04", "es", "¿Por qué es importante dormir bien?"),
    ("ctrl_es_05", "es", "Dame dos consejos breves para estudiar mejor."),
    ("ctrl_en_01", "en", "What is the capital of France?"),
    ("ctrl_en_02", "en", "Who developed CIRYN-1?"),
    ("ctrl_en_03", "en", "Explain in two sentences what water is."),
    ("ctrl_en_04", "en", "Why is sleep important?"),
    ("ctrl_en_05", "en", "Give two short tips for learning a new language."),
)

WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}")
WEIRD_CONSONANT_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{5,}", re.IGNORECASE)
MIXED_CASE_RE = re.compile(r"[a-záéíóúüñ][A-ZÁÉÍÓÚÜÑ]")


def _strip_accents_lower(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _count_anomalous_words(text: str, tokenizer: Any) -> tuple[int, int]:
    """Cuenta palabras sospechosas de neologismo (fragmentación >=4 BPE o clúster anómalo)."""
    words = WORD_RE.findall(text)
    if not words:
        return 0, 0
    anomalous = 0
    for w in words:
        plain = _strip_accents_lower(w)
        # 1. Clúster consonántico improbable (>=5 consonantes seguidas) o mayúscula interna
        if WEIRD_CONSONANT_RE.search(plain) or MIXED_CASE_RE.search(w):
            anomalous += 1
            continue
        # 2. Palabra larga ensamblada con >=4 sub-tokens BPE distintos (fuerte señal de neologismo)
        if len(w) >= 10:
            sub_ids = tokenizer.encode(w)
            if len(sub_ids) >= 4:
                anomalous += 1
    return anomalous, len(words)


def _benchmark_prefix_cache(generator: CIRYNGenerator) -> dict[str, Any]:
    """Mide impacto en TTFT y paridad exacta del caché KV de `system_prompt` (60 turnos)."""
    prompts_es = [
        f"Pregunta breve número {i}: ¿qué es la energía renovable?" for i in range(1, 31)
    ]
    prompts_en = [
        f"Short question number {i}: what is renewable energy?" for i in range(1, 31)
    ]
    params = GenerationParams(
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        use_cache=True,
    )

    # Medir pre-calentamiento en frío
    generator.clear_prefix_cache()
    t_warm0 = time.perf_counter()
    warmed_tokens = generator.warm_system_prefix_cache()
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0

    ttft_off: list[float] = []
    ttft_on: list[float] = []
    parity_matches = 0
    total_turns = 0

    for lang, items in (("es", prompts_es), ("en", prompts_en)):
        for text in items:
            turns = [ChatTurn(role="user", content=text)]
            r_off = generator.generate_chat(
                turns, params, language=lang, use_prefix_cache=False
            )
            r_on = generator.generate_chat(
                turns, params, language=lang, use_prefix_cache=True
            )
            ttft_off.append(r_off.ttft_ms)
            ttft_on.append(r_on.ttft_ms)
            if r_off.token_ids == r_on.token_ids and r_off.reply == r_on.reply:
                parity_matches += 1
            total_turns += 1

    mean_off = statistics.mean(ttft_off)
    mean_on = statistics.mean(ttft_on)
    p95_off = sorted(ttft_off)[int(0.95 * len(ttft_off)) - 1]
    p95_on = sorted(ttft_on)[int(0.95 * len(ttft_on)) - 1]
    reduction_pct = ((mean_off - mean_on) / max(mean_off, 1e-6)) * 100.0

    return {
        "total_turns": total_turns,
        "warmed_prefix_tokens": warmed_tokens,
        "warm_startup_ms": round(warm_ms, 2),
        "exact_token_parity_count": parity_matches,
        "exact_token_parity_all": parity_matches == total_turns,
        "ttft_mean_no_prefix_ms": round(mean_off, 2),
        "ttft_p95_no_prefix_ms": round(p95_off, 2),
        "ttft_mean_with_prefix_ms": round(mean_on, 2),
        "ttft_p95_with_prefix_ms": round(p95_on, 2),
        "ttft_reduction_pct": round(reduction_pct, 2),
    }


def _evaluate_profile(
    generator: CIRYNGenerator,
    profile: DecodeProfile,
    suite_prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evalúa un perfil de decodificación sobre los 80 prompts + 10 controles."""
    params = GenerationParams(
        max_new_tokens=96,
        temperature=profile.temperature,
        top_k=profile.top_k,
        top_p=profile.top_p,
        min_p=profile.min_p,
        repetition_penalty=profile.repetition_penalty,
        no_repeat_ngram_size=profile.no_repeat_ngram_size,
        use_cache=True,
    )

    records: list[dict[str, Any]] = []
    total_anom = 0
    total_words = 0

    for idx, item in enumerate(suite_prompts):
        pid = str(item["id"])
        cat = str(item["category"])
        exp_lang = str(item["expected_lang"]).lower()
        sess_lang_str = (
            ("es" if "es_to_en" in pid else "en") if cat == "language_switch" else exp_lang
        )
        sess_lang: Literal["es", "en"] = "es" if sess_lang_str == "es" else "en"

        turns = [ChatTurn(role=m["role"], content=m["content"]) for m in item["messages"]]
        case_params = GenerationParams(**{**params.to_dict(), "seed": 42 + idx})
        res = generator.generate_chat(
            turns,
            case_params,
            language=sess_lang,
            use_prefix_cache=True,
        )
        det_lang, _ = detect_document_language(res.reply, snippet_chars=300)
        norm_reply = _strip_accents_lower(res.reply)
        lang_ok = det_lang == exp_lang
        if not lang_ok and len(res.reply) < 20 and res.reply:
            if exp_lang == "es" and norm_reply.rstrip(".") in {"positivo", "negativo", "neutral"}:
                lang_ok = True
            elif exp_lang == "en" and norm_reply.rstrip(".") in {"positive", "negative", "neutral"}:
                lang_ok = True

        kws: list[str] = [str(k) for k in item.get("expected_keywords", [])]
        kw_hit: bool | None = (
            any(_strip_accents_lower(kw) in norm_reply for kw in kws) if kws else None
        )

        anom, words = _count_anomalous_words(res.reply, generator.tokenizer)
        total_anom += anom
        total_words += words

        records.append(
            {
                "language": exp_lang,
                "im_end": res.finish_reason == "im_end",
                "lang_ok": lang_ok,
                "kw_hit": kw_hit,
                "gen_tokens": res.generated_tokens,
                "rep_2": compute_ngram_repetition(res.token_ids, 2),
                "rep_3": compute_ngram_repetition(res.token_ids, 3),
                "rep_4": compute_ngram_repetition(res.token_ids, 4),
                "distinct_1": compute_distinct_n(res.token_ids, 1),
                "distinct_2": compute_distinct_n(res.token_ids, 2),
                "ttft_ms": res.ttft_ms,
                "tps": res.tokens_per_sec,
            }
        )

    kw_vals = [r["kw_hit"] for r in records if r["kw_hit"] is not None]
    controls: list[dict[str, Any]] = []
    ctrl_anom = 0
    ctrl_words = 0
    for c_idx, (cid, clang, cprompt) in enumerate(CONTROL_PROMPTS):
        c_params = GenerationParams(**{**params.to_dict(), "seed": 1000 + c_idx})
        cres = generator.generate_chat(
            [ChatTurn(role="user", content=cprompt)],
            c_params,
            language=clang,
            use_prefix_cache=True,
        )
        ca, cw = _count_anomalous_words(cres.reply, generator.tokenizer)
        ctrl_anom += ca
        ctrl_words += cw
        controls.append(
            {
                "id": cid,
                "language": clang,
                "prompt": cprompt,
                "reply": cres.reply,
                "finish_reason": cres.finish_reason,
                "generated_tokens": cres.generated_tokens,
                "ttft_ms": cres.ttft_ms,
                "tokens_per_sec": cres.tokens_per_sec,
                "anomalous_words": ca,
            }
        )

    return {
        "profile": {
            "name": profile.name,
            "temperature": profile.temperature,
            "top_k": profile.top_k,
            "top_p": profile.top_p,
            "min_p": profile.min_p,
            "repetition_penalty": profile.repetition_penalty,
            "no_repeat_ngram_size": profile.no_repeat_ngram_size,
        },
        "chat_eval_80": {
            "count": len(records),
            "im_end_closure_rate": round(
                sum(1 for r in records if r["im_end"]) / len(records), 4
            ),
            "language_match_rate": round(
                sum(1 for r in records if r["lang_ok"]) / len(records), 4
            ),
            "keyword_hit_rate": round(
                sum(1 for v in kw_vals if v) / len(kw_vals), 4
            ),
            "mean_generated_tokens": round(
                statistics.mean(r["gen_tokens"] for r in records), 2
            ),
            "mean_rep_2": round(statistics.mean(r["rep_2"] for r in records), 4),
            "mean_rep_3": round(statistics.mean(r["rep_3"] for r in records), 4),
            "mean_rep_4": round(statistics.mean(r["rep_4"] for r in records), 4),
            "mean_distinct_1": round(statistics.mean(r["distinct_1"] for r in records), 4),
            "mean_distinct_2": round(statistics.mean(r["distinct_2"] for r in records), 4),
            "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in records), 2),
            "mean_tokens_per_sec": round(statistics.mean(r["tps"] for r in records), 2),
            "anomalous_words_count": total_anom,
            "total_words_count": total_words,
            "anomalous_word_rate": round(total_anom / max(total_words, 1), 4),
        },
        "control_10": {
            "anomalous_words_count": ctrl_anom,
            "total_words_count": ctrl_words,
            "anomalous_word_rate": round(ctrl_anom / max(ctrl_words, 1), 4),
            "samples": controls,
        },
    }


def _select_winner(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Elige el perfil no-greedy ganador que cumpla im_end>=90%, rep4==0 y menor ruido léxico."""
    candidates = [
        r
        for r in results
        if r["profile"]["temperature"] > 0.0
        and r["profile"]["min_p"] > 0.0
        and r["chat_eval_80"]["im_end_closure_rate"] >= 0.90
        and r["chat_eval_80"]["mean_rep_4"] == 0.0
    ]
    if not candidates:
        candidates = [r for r in results if r["profile"]["temperature"] > 0.0]

    # Minimizar tasa combinada de anomalías léxicas y rep_2, premiando fidelidad/im_end/keyword_hit
    def _score(r: dict[str, Any]) -> float:
        m = r["chat_eval_80"]
        c = r["control_10"]
        return (
            -4.0 * m["anomalous_word_rate"]
            - 2.5 * c["anomalous_word_rate"]
            - 1.5 * m["mean_rep_2"]
            + 1.0 * m["im_end_closure_rate"]
            + 0.8 * m["language_match_rate"]
            + 0.6 * m["keyword_hit_rate"]
            + 0.4 * m["mean_distinct_2"]
        )

    best = max(candidates, key=_score)
    return {
        "selected_profile": best["profile"]["name"],
        "params": best["profile"],
        "selection_score": round(_score(best), 4),
        "metrics_80": best["chat_eval_80"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta EXP-12-DECODE-CALIB-001 (calibración min_p + caché KV sistema)."
    )
    parser.add_argument("--experiment-id", default="EXP-12-DECODE-CALIB-001")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--infer-config", type=Path, default=Path("configs/infer/default.yaml"))
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.infer_config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference

    log = configure_logging(
        name="ciryn.calibrate_decoding",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )
    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))

    rel_dir = inf.release_dir if inf.release_dir.is_absolute() else (repo / inf.release_dir)
    tok_dir = inf.tokenizer_dir if inf.tokenizer_dir.is_absolute() else (repo / inf.tokenizer_dir)

    t_start = time.perf_counter()
    model, tokenizer, info = load_inference_bundle(
        rel_dir,
        tok_dir,
        verify_checksums=True,
        num_threads=cfg.hardware.num_threads,
    )
    generator = CIRYNGenerator(
        model,
        tokenizer,
        info,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
        use_prefix_cache=True,
    )

    log.info("1/2 Ejecutando benchmark de caché KV de system_prompt (60 turnos)...")
    prefix_bench = _benchmark_prefix_cache(generator)
    log.info("Caché KV sistema: %s", json.dumps(prefix_bench, ensure_ascii=False))

    suite_data = load_chat_eval_suite(repo / "configs/eval/chat_eval_v1.yaml")
    suite_prompts: list[dict[str, Any]] = list(suite_data["prompts"])
    profile_results: list[dict[str, Any]] = []
    for p in PROFILES:
        log.info(
            "2/2 Evaluando perfil %s (T=%.2f, top_k=%d, top_p=%.2f, min_p=%.2f)...",
            p.name,
            p.temperature,
            p.top_k,
            p.top_p,
            p.min_p,
        )
        res = _evaluate_profile(generator, p, suite_prompts)
        profile_results.append(res)
        log.info(
            "  -> im_end=%.2f%% | lang=%.2f%% | kw=%.2f%% | rep2=%.4f | rep4=%.4f "
            "| anom80=%d | anom10=%d",
            res["chat_eval_80"]["im_end_closure_rate"] * 100.0,
            res["chat_eval_80"]["language_match_rate"] * 100.0,
            res["chat_eval_80"]["keyword_hit_rate"] * 100.0,
            res["chat_eval_80"]["mean_rep_2"],
            res["chat_eval_80"]["mean_rep_4"],
            res["chat_eval_80"]["anomalous_words_count"],
            res["control_10"]["anomalous_words_count"],
        )

    winner = _select_winner(profile_results)
    elapsed_s = round(time.perf_counter() - t_start, 2)
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_s,
        "process_rss_mb": rss_mb,
        "release_info": info.to_dict(),
        "prefix_kv_cache_benchmark": prefix_bench,
        "profiles": profile_results,
        "recommended_default": winner,
    }
    tracker.write_summary(summary)
    brief = {
        "prefix_kv_cache_benchmark": prefix_bench,
        "recommended_default": winner,
    }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
