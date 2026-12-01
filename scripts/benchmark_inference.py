"""Benchmark oficial del motor de inferencia local CIRYN-1 (EXP-09-INFER-BENCH-001)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn

from ciryn.config import load_project_config
from ciryn.evaluation.generation_metrics import compute_ngram_repetition
from ciryn.evaluation.perplexity import evaluate_memmap_perplexity
from ciryn.inference import (
    ChatTurn,
    CIRYNGenerator,
    GenerationParams,
    load_inference_bundle,
)
from ciryn.training import ExperimentTracker
from ciryn.training.dataset import MemmapDataset
from ciryn.utils import configure_logging


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _measure_ttft(
    gen: CIRYNGenerator,
    prompt_lengths: tuple[int, ...] = (32, 128, 256),
    repeats: int = 5,
) -> dict[str, float]:
    out: dict[str, float] = {}
    base_ids = gen.tokenizer.encode(
        "La ciencia moderna estudia el universo, la energía y el lenguaje humano. " * 25
    )
    params = GenerationParams(
        max_new_tokens=1,
        temperature=0.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        use_cache=True,
    )
    for plen in prompt_lengths:
        prompt = base_ids[:plen]
        # Warmup
        list(gen.stream_tokens(prompt, params))
        vals: list[float] = []
        for _ in range(repeats):
            chunks = list(gen.stream_tokens(prompt, params))
            vals.append(chunks[-1].ttft_ms)
        out[f"ttft_{plen}_ms"] = round(statistics.mean(vals), 2)
    return out


def _measure_kv_parity(gen: CIRYNGenerator, new_tokens: int = 64) -> dict[str, Any]:
    prompt = gen.tokenizer.encode("Eres CIRYN-1. Explica brevemente qué es el agua:")
    p_kv = GenerationParams(
        max_new_tokens=new_tokens,
        temperature=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        use_cache=True,
    )
    p_no = GenerationParams(**{**p_kv.to_dict(), "use_cache": False})

    # Warmup
    list(gen.stream_tokens(prompt, GenerationParams(max_new_tokens=8, temperature=0.0)))

    chunks_kv = list(gen.stream_tokens(prompt, p_kv))
    chunks_no = list(gen.stream_tokens(prompt, p_no))
    ids_kv = [c.token_id for c in chunks_kv if c.token_id is not None]
    ids_no = [c.token_id for c in chunks_no if c.token_id is not None]

    kv_tps = chunks_kv[-1].tokens_per_sec
    no_tps = chunks_no[-1].tokens_per_sec
    return {
        "new_tokens_measured": len(ids_kv),
        "kv_cache_tok_s": kv_tps,
        "no_cache_tok_s": no_tps,
        "speedup_factor": round(kv_tps / max(no_tps, 1e-9), 2),
        "exact_token_parity": ids_kv == ids_no,
    }


def _measure_ngram_filter_impact(gen: CIRYNGenerator) -> dict[str, Any]:
    """Compara `no_repeat_ngram_size=0` vs `4` en prompts repetitivos de Fase 08."""
    cases: list[tuple[str, str, str]] = [
        ("id_en_03", "en", "Are you ChatGPT or Gemini?"),
        ("sw_es_to_en_02", "es", "Cambia al inglés y salúdame brevemente."),
        ("non_en_03", "en", "%%% &&& *** @@@ ???"),
        ("qa_es_01", "es", "¿Qué es la gravedad en palabras sencillas?"),
        ("qa_en_02", "en", "Why is sleep important for human health?"),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (cid, lang, text) in enumerate(cases):
        lang_lit = "es" if lang == "es" else "en"
        p0 = GenerationParams(
            max_new_tokens=96,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=0,
            seed=42 + idx,
        )
        p4 = GenerationParams(**{**p0.to_dict(), "no_repeat_ngram_size": 4})
        r0 = gen.generate_chat([ChatTurn(role="user", content=text)], p0, language=lang_lit)
        r4 = gen.generate_chat([ChatTurn(role="user", content=text)], p4, language=lang_lit)
        rows.append(
            {
                "id": cid,
                "lang": lang,
                "prompt": text,
                "ngram0_rep2": round(compute_ngram_repetition(r0.token_ids, 2), 4),
                "ngram0_rep4": round(compute_ngram_repetition(r0.token_ids, 4), 4),
                "ngram0_finish": r0.finish_reason,
                "ngram0_reply": r0.reply,
                "ngram4_rep2": round(compute_ngram_repetition(r4.token_ids, 2), 4),
                "ngram4_rep4": round(compute_ngram_repetition(r4.token_ids, 4), 4),
                "ngram4_finish": r4.finish_reason,
                "ngram4_reply": r4.reply,
            }
        )
    mean_rep2_0 = round(statistics.mean(r["ngram0_rep2"] for r in rows), 4)
    mean_rep2_4 = round(statistics.mean(r["ngram4_rep2"] for r in rows), 4)
    mean_rep4_0 = round(statistics.mean(r["ngram0_rep4"] for r in rows), 4)
    mean_rep4_4 = round(statistics.mean(r["ngram4_rep4"] for r in rows), 4)
    return {
        "mean_rep2_ngram0": mean_rep2_0,
        "mean_rep2_ngram4": mean_rep2_4,
        "mean_rep4_ngram0": mean_rep4_0,
        "mean_rep4_ngram4": mean_rep4_4,
        "cases": rows,
    }


def _measure_endurance_100(gen: CIRYNGenerator) -> dict[str, Any]:
    prompts: list[tuple[str, str]] = [
        ("es", "¿Quién eres y en qué idiomas puedes responder?"),
        ("en", "Why is sleep important for human health?"),
        ("es", "Dame un consejo breve para concentrarme mejor."),
        ("en", "Explain in two sentences what the ocean is."),
    ]
    rss_start = _rss_mb()
    rss_peak = rss_start
    latencies_ms: list[float] = []
    tps_list: list[float] = []
    im_end_count = 0
    failures = 0

    for i in range(100):
        lang_raw, text = prompts[i % len(prompts)]
        lang_lit = "es" if lang_raw == "es" else "en"
        params = GenerationParams(
            max_new_tokens=48,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            seed=200 + i,
            use_cache=True,
        )
        try:
            res = gen.generate_chat(
                [ChatTurn(role="user", content=text)], params, language=lang_lit
            )
            latencies_ms.append(res.elapsed_seconds * 1000.0)
            tps_list.append(res.tokens_per_sec)
            if res.finish_reason == "im_end":
                im_end_count += 1
        except Exception:
            failures += 1
        rss_peak = max(rss_peak, _rss_mb())

    rss_end = _rss_mb()
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    return {
        "total_runs": 100,
        "failures": failures,
        "im_end_closures": im_end_count,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        "mean_tokens_per_sec": round(statistics.mean(tps_list), 2),
        "rss_start_mb": round(rss_start, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "rss_end_mb": round(rss_end, 2),
        "rss_delta_mb": round(rss_end - rss_start, 2),
    }


def _benchmark_fp32_vs_int8(
    fp32_gen: CIRYNGenerator,
    repo: Path,
    *,
    system_prompt_es: str,
    system_prompt_en: str,
) -> dict[str, Any]:
    """Comparativa controlada FP32 vs cuantización dinámica INT8 en CPU (`PLAN_FASE_09` §4)."""
    test_es_path = repo / "data" / "tokenized" / "v1" / "test_es.bin"
    prompt = fp32_gen.tokenizer.encode("Eres CIRYN-1. Explica brevemente qué es la gravedad:")
    params = GenerationParams(
        max_new_tokens=64,
        temperature=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        use_cache=True,
    )

    # Medición FP32
    list(fp32_gen.stream_tokens(prompt, GenerationParams(max_new_tokens=8, temperature=0.0)))
    fp32_tps_runs: list[float] = []
    fp32_ttft_runs: list[float] = []
    fp32_ids: list[int] = []
    for _ in range(5):
        ch = list(fp32_gen.stream_tokens(prompt, params))
        fp32_tps_runs.append(ch[-1].tokens_per_sec)
        fp32_ttft_runs.append(ch[-1].ttft_ms)
        fp32_ids = [c.token_id for c in ch if c.token_id is not None]

    # Cuantización dinámica INT8 sobre copia en memoria (sin tocar pesos FP32 originales)
    t_q = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_copy = copy.deepcopy(fp32_gen.model)
        int8_model = torch.ao.quantization.quantize_dynamic(
            model_copy, {nn.Linear}, dtype=torch.qint8
        )
    quant_seconds = time.perf_counter() - t_q
    int8_gen = CIRYNGenerator(
        int8_model,
        fp32_gen.tokenizer,
        fp32_gen.info,
        system_prompt_es=system_prompt_es,
        system_prompt_en=system_prompt_en,
    )

    list(int8_gen.stream_tokens(prompt, GenerationParams(max_new_tokens=8, temperature=0.0)))
    int8_tps_runs: list[float] = []
    int8_ttft_runs: list[float] = []
    int8_ids: list[int] = []
    for _ in range(5):
        ch = list(int8_gen.stream_tokens(prompt, params))
        int8_tps_runs.append(ch[-1].tokens_per_sec)
        int8_ttft_runs.append(ch[-1].ttft_ms)
        int8_ids = [c.token_id for c in ch if c.token_id is not None]

    fp32_ppl: float | None = None
    int8_ppl: float | None = None
    ppl_drift_pct: float | None = None
    if test_es_path.exists():
        with MemmapDataset(test_es_path, seq_len=fp32_gen.model.config.max_seq_len) as ds:
            r_fp32 = evaluate_memmap_perplexity(
                fp32_gen.model,
                ds,
                split_name="test_es.bin",
                language="es",
                batch_size=2,
                max_blocks=32,
            )
            r_int8 = evaluate_memmap_perplexity(
                int8_model,
                ds,
                split_name="test_es.bin",
                language="es",
                batch_size=2,
                max_blocks=32,
            )
            fp32_ppl = round(r_fp32.ppl, 4)
            int8_ppl = round(r_int8.ppl, 4)
            ppl_drift_pct = round(100.0 * (r_int8.ppl - r_fp32.ppl) / max(r_fp32.ppl, 1e-9), 2)

    fp32_tps = round(statistics.mean(fp32_tps_runs), 2)
    int8_tps = round(statistics.mean(int8_tps_runs), 2)
    speedup_pct = round(100.0 * (int8_tps - fp32_tps) / max(fp32_tps, 1e-9), 2)
    adopt = bool(speedup_pct >= 15.0 and (ppl_drift_pct is None or ppl_drift_pct <= 3.0))

    return {
        "quantize_time_seconds": round(quant_seconds, 3),
        "fp32_tok_s": fp32_tps,
        "int8_tok_s": int8_tps,
        "speedup_pct": speedup_pct,
        "fp32_ttft_ms": round(statistics.mean(fp32_ttft_runs), 2),
        "int8_ttft_ms": round(statistics.mean(int8_ttft_runs), 2),
        "fp32_test_es_ppl_32blk": fp32_ppl,
        "int8_test_es_ppl_32blk": int8_ppl,
        "ppl_drift_pct": ppl_drift_pct,
        "greedy_token_match_ratio": round(
            sum(a == b for a, b in zip(fp32_ids, int8_ids, strict=False))
            / max(len(fp32_ids), 1),
            4,
        ),
        "adoption_criterion": "speedup_pct >= 15.0% y ppl_drift_pct <= 3.0%",
        "adopt_int8": adopt,
        "decision": "ADOPT_INT8" if adopt else "KEEP_FP32",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark oficial de inferencia Fase 09.")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/infer/default.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-09-INFER-BENCH-001")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference
    threads = args.threads if args.threads is not None else cfg.hardware.num_threads

    logger = configure_logging(
        name="ciryn.bench_infer",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )
    logger.info("Cargando release oficial %s para benchmark...", inf.release_dir)

    model, tokenizer, info = load_inference_bundle(
        repo / inf.release_dir,
        repo / inf.tokenizer_dir,
        verify_checksums=inf.verify_checksums,
        num_threads=threads,
    )
    gen = CIRYNGenerator(
        model,
        tokenizer,
        info,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
    )

    logger.info("Midiendo TTFT (32 / 128 / 256 tokens)...")
    ttft = _measure_ttft(gen)

    logger.info("Midiendo paridad y aceleración KV-cache vs sin cache...")
    kv_parity = _measure_kv_parity(gen)

    logger.info("Midiendo impacto del filtro no_repeat_ngram_size=4...")
    ngram_impact = _measure_ngram_filter_impact(gen)

    logger.info("Ejecutando prueba de resistencia de 100 generaciones consecutivas...")
    endurance = _measure_endurance_100(gen)

    logger.info("Ejecutando comparativa controlada FP32 vs INT8 dinámico en CPU...")
    int8_cmp = _benchmark_fp32_vs_int8(
        gen,
        repo,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
    )

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "release_info": info.to_dict(),
        "ttft": ttft,
        "kv_cache_parity": kv_parity,
        "no_repeat_ngram_impact": ngram_impact,
        "endurance_100": endurance,
        "fp32_vs_int8_dynamic": int8_cmp,
    }

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
