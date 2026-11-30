"""Benchmarks técnicos reales de inferencia CPU (carga, TTFT, KV-cache, RAM, 100 gens)."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from ciryn.config.schema import ModelConfig
from ciryn.evaluation.generation_metrics import generate_text
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer


@torch.no_grad()
def run_technical_benchmarks(
    model_cfg: ModelConfig,
    *,
    model_path: Path,
    expected_sha256: str,
    tokenizer: CIRYNTokenizer,
    prefill_lengths: Sequence[int] = (32, 128, 256),
    gen_tokens: int = 64,
    stability_runs: int = 100,
    stability_gen_tokens: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Mide rendimiento técnico y estabilidad de inferencia local en CPU FP32."""
    proc = psutil.Process()
    gc.collect()
    rss_before_load = proc.memory_info().rss / (1024.0 * 1024.0)

    # 1. Tiempo de carga + verificación criptográfica SHA-256
    t_load = time.perf_counter()
    model = CIRYNTransformer(model_cfg)
    model.load_safetensors(model_path, device="cpu", expected_sha256=expected_sha256)
    model.eval()
    load_verify_seconds = time.perf_counter() - t_load
    rss_after_load = proc.memory_info().rss / (1024.0 * 1024.0)
    artifact_size_mb = model_path.stat().st_size / (1024.0 * 1024.0)

    # 2. Latencia TTFT (prefill + primer logit) para longitudes 32, 128, 256
    ttft_results: list[dict[str, Any]] = []
    for plen in prefill_lengths:
        if plen >= model_cfg.max_seq_len:
            continue
        inp = torch.randint(16, model_cfg.vocab_size, (1, plen), dtype=torch.long)
        # Warmup
        _ = model(inp, use_cache=True)
        times_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = model(inp, use_cache=True)
            _ = int(torch.argmax(out.logits[0, -1]).item())
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        ttft_results.append(
            {
                "prompt_tokens": plen,
                "mean_ttft_ms": round(sum(times_ms) / len(times_ms), 2),
                "min_ttft_ms": round(min(times_ms), 2),
                "max_ttft_ms": round(max(times_ms), 2),
            }
        )

    # 3. Velocidad con KV-cache vs sin KV-cache + verificación de paridad exacta
    bench_prompt = (
        "La inteligencia artificial moderna estudia algoritmos capaces de aprender "
        "representaciones estadísticas complejas a partir de grandes volúmenes de texto."
    )
    sample_kv, ids_kv = generate_text(
        model,
        tokenizer,
        bench_prompt,
        expected_lang="es",
        regime="bench_kv",
        max_new_tokens=gen_tokens,
        temperature=0.0,
        repetition_penalty=1.0,
        seed=seed,
        use_cache=True,
    )
    sample_no_kv, ids_no_kv = generate_text(
        model,
        tokenizer,
        bench_prompt,
        expected_lang="es",
        regime="bench_no_kv",
        max_new_tokens=gen_tokens,
        temperature=0.0,
        repetition_penalty=1.0,
        seed=seed,
        use_cache=False,
    )
    kv_parity_exact = ids_kv == ids_no_kv
    kv_speedup = sample_no_kv.elapsed_seconds / max(sample_kv.elapsed_seconds, 1e-9)

    # 4. Prueba de resistencia: N generaciones consecutivas midiendo RAM y CPU
    stability_prompts = [
        "La ciencia moderna busca comprender",
        "Modern science aims to understand",
        "En la historia de la tecnología",
        "Throughout the history of computing",
    ]
    gc.collect()
    rss_stab_start = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_rss_mb = max(rss_before_load, rss_after_load, rss_stab_start)
    proc.cpu_percent(interval=None)  # Inicializa contador CPU

    run_ms_list: list[float] = []
    run_tok_s_list: list[float] = []
    cpu_samples: list[float] = []
    failures = 0

    for idx in range(stability_runs):
        prompt = stability_prompts[idx % len(stability_prompts)]
        try:
            s_run, _ = generate_text(
                model,
                tokenizer,
                prompt,
                expected_lang="es" if idx % 2 == 0 else "en",
                regime="stability",
                max_new_tokens=stability_gen_tokens,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.15,
                seed=seed + idx,
                use_cache=True,
            )
            run_ms_list.append(s_run.elapsed_seconds * 1000.0)
            run_tok_s_list.append(s_run.tokens_per_sec)
        except Exception:
            failures += 1
        cur_rss = proc.memory_info().rss / (1024.0 * 1024.0)
        if cur_rss > peak_rss_mb:
            peak_rss_mb = cur_rss
        if (idx + 1) % 20 == 0:
            cpu_samples.append(proc.cpu_percent(interval=None))

    rss_stab_end = proc.memory_info().rss / (1024.0 * 1024.0)
    run_ms_arr = np.asarray(run_ms_list, dtype=np.float64)

    return {
        "artifact_size_mb": round(artifact_size_mb, 2),
        "load_verify_seconds": round(load_verify_seconds, 4),
        "rss_before_load_mb": round(rss_before_load, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "ttft_by_prompt_length": ttft_results,
        "kv_cache_comparison": {
            "prompt_tokens": sample_kv.prompt_tokens,
            "generated_tokens": sample_kv.generated_tokens,
            "with_kv_cache_tok_per_sec": sample_kv.tokens_per_sec,
            "with_kv_cache_seconds": sample_kv.elapsed_seconds,
            "without_kv_cache_tok_per_sec": sample_no_kv.tokens_per_sec,
            "without_kv_cache_seconds": sample_no_kv.elapsed_seconds,
            "kv_cache_speedup_x": round(kv_speedup, 2),
            "exact_token_parity": kv_parity_exact,
        },
        "stability_stress_test": {
            "runs_planned": stability_runs,
            "runs_completed": len(run_ms_list),
            "failures": failures,
            "gen_tokens_per_run": stability_gen_tokens,
            "mean_run_ms": round(float(run_ms_arr.mean()), 2) if len(run_ms_arr) else 0.0,
            "p95_run_ms": (
                round(float(np.percentile(run_ms_arr, 95)), 2) if len(run_ms_arr) else 0.0
            ),
            "mean_tokens_per_sec": (
                round(sum(run_tok_s_list) / len(run_tok_s_list), 2) if run_tok_s_list else 0.0
            ),
            "rss_start_mb": round(rss_stab_start, 2),
            "rss_end_mb": round(rss_stab_end, 2),
            "rss_delta_mb": round(rss_stab_end - rss_stab_start, 2),
            "cpu_percent_mean_samples": (
                round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else None
            ),
        },
    }
