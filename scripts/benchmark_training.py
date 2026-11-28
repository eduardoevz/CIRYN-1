"""Calibración real en CPU del bucle completo (memmap + AdamW + checkpoint I/O) — Fase 05."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from ciryn.config import TrainConfig, load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.training import (
    ExperimentTracker,
    MemmapDataset,
    TrainingState,
    build_adamw_optimizer,
    collect_unique_trainable_params,
    compute_cosine_warmup_lr,
    load_training_checkpoint,
    save_training_checkpoint,
    set_optimizer_lr,
)
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def _benchmark_full_loop(
    repo_root: Path,
    *,
    profile_rel: str,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    num_threads: int,
    warmup_opt_steps: int,
    timed_opt_steps: int,
    measure_checkpoint_io: bool,
    seed: int,
) -> dict[str, Any]:
    cfg = load_project_config(
        repo_root / "configs" / "base.yaml",
        override_paths=(repo_root / profile_rel,),
        env={},
        resolve_root=repo_root,
    )
    assert cfg.model is not None

    set_global_seed(seed)
    active_threads = configure_cpu_threads(num_threads)

    train_cfg = TrainConfig(
        seq_len=seq_len,
        micro_batch_size=batch_size,
        grad_accum_steps=grad_accum,
        max_steps=max(100, warmup_opt_steps + timed_opt_steps + 10),
        warmup_steps=10,
    )

    model = CIRYNTransformer(cfg.model)
    model.train()
    optimizer, optim_stats = build_adamw_optimizer(model, train_cfg)
    unique_params = collect_unique_trainable_params(model)
    rng = np.random.default_rng(seed)

    train_bin = repo_root / "data" / "tokenized" / "v1" / "train.bin"
    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    step_times: list[float] = []
    first_loss = 0.0
    last_loss = 0.0

    with MemmapDataset(train_bin, seq_len=seq_len) as ds:
        total_steps = warmup_opt_steps + timed_opt_steps
        for step in range(total_steps):
            lr = compute_cosine_warmup_lr(
                step,
                max_steps=train_cfg.max_steps,
                warmup_steps=train_cfg.warmup_steps,
                lr_max=train_cfg.lr_max,
                lr_min=train_cfg.lr_min,
            )
            set_optimizer_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)

            t0 = time.perf_counter()
            step_loss = 0.0
            for _ in range(grad_accum):
                x, y = ds.sample_batch(batch_size, rng)
                out = model(x, targets=y)
                assert out.loss is not None
                step_loss += float(out.loss.item()) / float(grad_accum)
                (out.loss / float(grad_accum)).backward()

            torch.nn.utils.clip_grad_norm_(unique_params, train_cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            dt = time.perf_counter() - t0

            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb

            if step == warmup_opt_steps:
                first_loss = step_loss
            last_loss = step_loss
            if step >= warmup_opt_steps:
                step_times.append(dt)

    ckpt_io: dict[str, Any] | None = None
    if measure_checkpoint_io:
        tmp_ckpt_root = repo_root / "checkpoints" / "_bench_tmp_io"
        shutil.rmtree(tmp_ckpt_root, ignore_errors=True)
        try:
            state = TrainingState(
                global_step=timed_opt_steps,
                tokens_seen=timed_opt_steps * train_cfg.tokens_per_step,
                best_val_loss=last_loss,
                experiment_id="EXP-05-BENCH-IO",
                elapsed_train_seconds=sum(step_times),
            )
            info = save_training_checkpoint(
                tmp_ckpt_root,
                model=model,
                optimizer=optimizer,
                sampler_rng=rng,
                state=state,
                config_resolved=cfg.model_dump(mode="json"),
                update_latest_pointer=True,
            )
            t_load = time.perf_counter()
            fresh_model = CIRYNTransformer(cfg.model)
            fresh_opt, _ = build_adamw_optimizer(fresh_model, train_cfg)
            fresh_rng = np.random.default_rng(0)
            load_training_checkpoint(
                info.path,
                model=fresh_model,
                optimizer=fresh_opt,
                sampler_rng=fresh_rng,
                verify_checksums=True,
            )
            load_seconds = time.perf_counter() - t_load
            rss_after_io = proc.memory_info().rss / (1024.0 * 1024.0)
            if rss_after_io > peak_rss_mb:
                peak_rss_mb = rss_after_io
            ckpt_io = {
                "size_mb": round(info.total_bytes / (1024.0 * 1024.0), 2),
                "save_seconds": round(info.save_seconds, 3),
                "load_verify_seconds": round(load_seconds, 3),
            }
            del fresh_model, fresh_opt
        finally:
            shutil.rmtree(tmp_ckpt_root, ignore_errors=True)

    mean_opt_s = sum(step_times) / len(step_times)
    tokens_per_opt_step = batch_size * seq_len * grad_accum
    tokens_per_sec = float(tokens_per_opt_step) / mean_opt_s
    param_count = model.count_parameters()
    flops_per_token = 6.0 * param_count + 12.0 * cfg.model.n_layers * seq_len * cfg.model.d_model
    effective_gflops = (flops_per_token * tokens_per_sec) / 1.0e9

    def _hours(total_tokens: int, overhead_factor: float = 1.0) -> float:
        return round(((float(total_tokens) / tokens_per_sec) * overhead_factor) / 3600.0, 2)

    del model, optimizer, unique_params
    gc.collect()

    return {
        "profile": cfg.model.name,
        "config_file": profile_rel,
        "parameters": param_count,
        "optimizer_stats": optim_stats,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum": grad_accum,
        "tokens_per_opt_step": tokens_per_opt_step,
        "num_threads": active_threads,
        "warmup_opt_steps": warmup_opt_steps,
        "timed_opt_steps": timed_opt_steps,
        "timed_tokens_total": timed_opt_steps * tokens_per_opt_step,
        "mean_opt_step_s": round(mean_opt_s, 3),
        "min_opt_step_s": round(min(step_times), 3),
        "max_opt_step_s": round(max(step_times), 3),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "effective_gflops": round(effective_gflops, 2),
        "first_timed_loss": round(first_loss, 4),
        "last_timed_loss": round(last_loss, 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "checkpoint_io": ckpt_io,
        "phase06_projections_hours": {
            "pure_100m": _hours(100_000_000, 1.0),
            "realistic_100m_plus5pct": _hours(100_000_000, 1.05),
            "pure_212m_chinchilla": _hours(212_000_000, 1.0),
            "realistic_212m_plus5pct": _hours(212_000_000, 1.05),
            "pure_230m_1epoch": _hours(230_015_443, 1.0),
            "realistic_230m_plus5pct": _hours(230_015_443, 1.05),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark real de entrenamiento completo con AdamW + memmap (EXP-05)."
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="EXP-05-BENCH-SMALL",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    logger = configure_logging(
        name="ciryn.benchmark_training",
        log_file=repo_root / "logs" / f"{args.experiment_id}.jsonl",
    )

    # Casos calibrados con datos reales dataset_v1 + AdamW + clip_grad_norm
    cases: list[tuple[str, int, int, int, int, int, int, bool]] = [
        ("configs/model/micro_7m.yaml", 4, 256, 8, 4, 1, 8, False),
        ("configs/model/small_10m.yaml", 2, 512, 8, 3, 1, 10, False),
        ("configs/model/small_10m.yaml", 2, 512, 8, 4, 1, 10, False),
        ("configs/model/small_10m.yaml", 2, 512, 32, 4, 1, 4, True),
        ("configs/model/small_10m.yaml", 4, 512, 8, 4, 1, 5, False),
    ]

    tracker = ExperimentTracker(
        repo_root / "experiments",
        args.experiment_id,
        repo_root=repo_root,
    )
    meta = tracker.record_metadata(
        {
            "experiment_id": args.experiment_id,
            "seed": args.seed,
            "cases": [
                {
                    "profile": c[0],
                    "batch_size": c[1],
                    "seq_len": c[2],
                    "grad_accum": c[3],
                    "threads": c[4],
                    "warmup_opt_steps": c[5],
                    "timed_opt_steps": c[6],
                    "measure_checkpoint_io": c[7],
                }
                for c in cases
            ],
        }
    )

    results: list[dict[str, Any]] = []
    for profile, bsz, seq_len, accum, threads, warmup, timed, measure_io in cases:
        logger.info(
            "Perfilando bucle completo %s | B=%d T=%d accum=%d th=%d (%d opt-steps)...",
            profile,
            bsz,
            seq_len,
            accum,
            threads,
            timed,
        )
        res = _benchmark_full_loop(
            repo_root,
            profile_rel=profile,
            batch_size=bsz,
            seq_len=seq_len,
            grad_accum=accum,
            num_threads=threads,
            warmup_opt_steps=warmup,
            timed_opt_steps=timed,
            measure_checkpoint_io=measure_io,
            seed=args.seed,
        )
        results.append(res)
        tracker.log_metric({"event": "benchmark_case", **res})
        logger.info(
            "-> %s (B=%d, accum=%d, th=%d): %.1f tok/s | %.2f GF/s | RSS=%.1f MB | "
            "212M=%.1f h",
            res["profile"],
            bsz,
            accum,
            threads,
            res["tokens_per_sec"],
            res["effective_gflops"],
            res["peak_rss_mb"],
            res["phase06_projections_hours"]["realistic_212m_plus5pct"],
        )

    small_cases = [r for r in results if r["profile"] == "CIRYN-1-Small"]
    best_small = max(small_cases, key=lambda r: float(r["tokens_per_sec"]))

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": meta["git_commit"],
        "seed": args.seed,
        "note": (
            "Medición real de bucle completo de entrenamiento: MemmapDataset uint16 "
            "(dataset_v1/train.bin) + forward + backward + grad_accum + clip_grad_norm + AdamW."
        ),
        "recommended_small_config": {
            "batch_size": best_small["batch_size"],
            "seq_len": best_small["seq_len"],
            "grad_accum_bench": best_small["grad_accum"],
            "num_threads": best_small["num_threads"],
            "tokens_per_sec": best_small["tokens_per_sec"],
            "peak_rss_mb": best_small["peak_rss_mb"],
            "phase06_projections_hours": best_small["phase06_projections_hours"],
        },
        "benchmarks": results,
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
