"""Micro-benchmark real en CPU de forward + backward para CIRYN-1-Micro y Small (Fase 04)."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
import torch

from ciryn.config import load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def _git_commit_short(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _benchmark_case(
    repo_root: Path,
    profile_rel: str,
    *,
    batch_size: int,
    seq_len: int,
    num_threads: int,
    warmup_steps: int,
    timed_steps: int,
    seed: int,
) -> dict[str, Any]:
    cfg = load_project_config(
        repo_root / "configs" / "base.yaml",
        override_paths=(repo_root / profile_rel,),
        env={},
    )
    assert cfg.model is not None

    set_global_seed(seed)
    active_threads = configure_cpu_threads(num_threads)

    model = CIRYNTransformer(cfg.model)
    model.train()
    param_count = model.count_parameters()
    non_emb_count = model.count_parameters(non_embedding=True)

    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_before_mb

    x = torch.randint(0, cfg.model.vocab_size, (batch_size, seq_len), dtype=torch.long)
    y = torch.randint(0, cfg.model.vocab_size, (batch_size, seq_len), dtype=torch.long)

    # Warmup para estabilizar cachés/allocators de MKL-DNN
    for _ in range(warmup_steps):
        model.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        assert out.loss is not None
        out.loss.backward()

    step_times: list[float] = []
    last_loss = 0.0
    for _ in range(timed_steps):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        out = model(x, targets=y)
        assert out.loss is not None
        out.loss.backward()
        step_times.append(time.perf_counter() - t0)
        last_loss = float(out.loss.item())
        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss_mb:
            peak_rss_mb = cur_rss

    mean_s = sum(step_times) / len(step_times)
    tokens_per_step = batch_size * seq_len
    tokens_per_sec = tokens_per_step / mean_s
    # FLOPs aproximados por paso forward+backward: 6 * N * tokens + atención 12 * L * T * d * tokens
    flops_per_token = 6.0 * param_count + 12.0 * cfg.model.n_layers * seq_len * cfg.model.d_model
    gflops_effective = (flops_per_token * tokens_per_sec) / 1.0e9

    del model, x, y, out
    gc.collect()

    return {
        "profile": cfg.model.name,
        "config_file": profile_rel,
        "parameters": param_count,
        "non_embedding_parameters": non_emb_count,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_step": tokens_per_step,
        "num_threads": active_threads,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "mean_step_ms": round(mean_s * 1000.0, 2),
        "min_step_ms": round(min(step_times) * 1000.0, 2),
        "max_step_ms": round(max(step_times) * 1000.0, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "effective_gflops": round(gflops_effective, 2),
        "initial_random_loss": round(last_loss, 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "est_hours_100m_tokens": round((100_000_000.0 / tokens_per_sec) / 3600.0, 2),
        "est_hours_212m_tokens": round((212_000_000.0 / tokens_per_sec) / 3600.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Micro-benchmark CPU real CIRYNTransformer.")
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=f"EXP-04-{datetime.now(UTC).strftime('%Y%m%d')}-001",
    )
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--timed-steps", type=int, default=10)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    logger = configure_logging(name="ciryn.benchmark_model")

    cases = [
        ("configs/model/micro_7m.yaml", 4, 256, 4),
        ("configs/model/small_10m.yaml", 2, 512, 3),
        ("configs/model/small_10m.yaml", 2, 512, 4),
        ("configs/model/small_10m.yaml", 4, 512, 3),
        ("configs/model/small_10m.yaml", 4, 512, 4),
    ]

    results: list[dict[str, Any]] = []
    for profile_rel, bsz, seq_len, threads in cases:
        logger.info(
            "Perfilando %s | B=%d T=%d threads=%d (%d pasos)...",
            profile_rel,
            bsz,
            seq_len,
            threads,
            args.timed_steps,
        )
        res = _benchmark_case(
            repo_root,
            profile_rel,
            batch_size=bsz,
            seq_len=seq_len,
            num_threads=threads,
            warmup_steps=args.warmup_steps,
            timed_steps=args.timed_steps,
            seed=42,
        )
        results.append(res)
        logger.info(
            "Resultado %s (B=%d, T=%d, th=%d): %.1f ms/step | %.1f tok/s | %.2f GF/s | RSS=%.1f MB",
            res["profile"],
            bsz,
            seq_len,
            threads,
            res["mean_step_ms"],
            res["tokens_per_sec"],
            res["effective_gflops"],
            res["peak_rss_mb"],
        )

    snap = collect_hardware_snapshot()
    summary = {
        "experiment_id": args.experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_short(repo_root),
        "seed": 42,
        "note": "Medición real de forward+backward (sin paso AdamW ni E/S de disco).",
        "benchmarks": results,
        "hardware_snapshot": snap.to_dict(),
    }

    exp_dir = repo_root / "experiments" / args.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
