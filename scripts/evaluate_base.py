"""Evaluación oficial reproducible del modelo base CIRYN-1 (Fase 07 / Puerta Alpha)."""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.evaluation import (
    compute_bilingual_gap,
    evaluate_memmap_perplexity,
    evaluate_prompt_suite,
    run_technical_benchmarks,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, MemmapDataset, compute_file_sha256
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def _verify_dir_checksums(target_dir: Path) -> dict[str, str]:
    checksum_path = target_dir / "checksums.json"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Falta checksums.json en {target_dir}")
    expected: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
    for filename, expected_hash in expected.items():
        fpath = target_dir / filename
        if not fpath.exists():
            raise FileNotFoundError(f"Archivo listado en checksums.json ausente: {fpath}")
        actual = compute_file_sha256(fpath)
        if actual != expected_hash:
            raise ValueError(
                f"Corrupción detectada en {target_dir.name}/{filename}: "
                f"esperado {expected_hash}, obtenido {actual}."
            )
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluación lingüística, multilingüe y técnica del modelo base (Fase 07)."
    )
    parser.add_argument("--experiment-id", type=str, default="EXP-07-EVAL-BASE-001")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval/base_eval.yaml"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config, repo / args.eval_config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None and cfg.evaluation is not None

    active_threads = configure_cpu_threads(args.threads)
    set_global_seed(args.seed)
    logger = configure_logging(
        name="ciryn.evaluate_base",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    eval_cfg = cfg.evaluation
    tokenized_dir = (repo / eval_cfg.tokenized_dir).resolve()
    tokenizer_dir = (repo / eval_cfg.tokenizer_dir).resolve()
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir, verify_checksum=True)

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    meta = tracker.record_metadata(
        {
            **cfg.model_dump(mode="json"),
            "effective_runtime": {
                "experiment_id": args.experiment_id,
                "active_threads": active_threads,
                "seed": args.seed,
            },
        }
    )

    ckpt_exp_root = cfg.paths.checkpoint_dir / "EXP-06-PRETRAIN-SMALL-001"
    release_dir = cfg.paths.checkpoint_dir / "releases" / "CIRYN-1-small-v0.5.0-pretrain"

    targets: list[tuple[str, int, int, Path | None]] = [
        ("0M_random_init", 0, 0, None),
        ("50M_step_00001526", 1526, 50_003_968, ckpt_exp_root / "step_00001526"),
        ("100M_step_00003052", 3052, 100_007_936, ckpt_exp_root / "step_00003052"),
        ("150M_step_00004578", 4578, 150_011_904, ckpt_exp_root / "step_00004578"),
        ("212M_v0.5.0-pretrain", 6470, 212_008_960, release_dir),
    ]

    progression: list[dict[str, Any]] = []
    final_model_sha = ""

    with ExitStack() as stack:
        test_es_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_es.bin", seq_len=eval_cfg.seq_len)
        )
        test_en_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_en.bin", seq_len=eval_cfg.seq_len)
        )

        for label, step, tokens_trained, ckpt_dir in targets:
            logger.info(
                "Evaluando %s sobre test_es y test_en (%d bloques/idioma)...",
                label,
                eval_cfg.eval_blocks_per_lang,
            )
            set_global_seed(args.seed)
            model = CIRYNTransformer(cfg.model)
            model_sha = "random_init_seed_42"
            if ckpt_dir is not None:
                hashes = _verify_dir_checksums(ckpt_dir)
                model_sha = hashes["model.safetensors"]
                model.load_safetensors(
                    ckpt_dir / "model.safetensors",
                    device="cpu",
                    expected_sha256=model_sha,
                )
            model.eval()

            es_res = evaluate_memmap_perplexity(
                model,
                test_es_ds,
                split_name="test_es.bin",
                language="es",
                batch_size=eval_cfg.batch_size,
                max_blocks=eval_cfg.eval_blocks_per_lang,
            )
            en_res = evaluate_memmap_perplexity(
                model,
                test_en_ds,
                split_name="test_en.bin",
                language="en",
                batch_size=eval_cfg.batch_size,
                max_blocks=eval_cfg.eval_blocks_per_lang,
            )
            gap = compute_bilingual_gap(es_res, en_res)

            entry = {
                "label": label,
                "step": step,
                "tokens_trained": tokens_trained,
                "model_sha256": model_sha,
                "test_es": es_res.to_dict(),
                "test_en": en_res.to_dict(),
                "bilingual_gap": gap,
            }
            progression.append(entry)
            tracker.log_metric({"event": "checkpoint_test_eval", **entry})
            logger.info(
                "-> %s | test_es=%.4f (PPL %.2f ±%.2f) | test_en=%.4f (PPL %.2f ±%.2f) | "
                "ratio=%.3f",
                label,
                es_res.loss,
                es_res.ppl,
                es_res.ppl_ci95_high - es_res.ppl,
                en_res.loss,
                en_res.ppl,
                en_res.ppl_ci95_high - en_res.ppl,
                gap["ppl_ratio_es_over_en"],
            )

            if label == "212M_v0.5.0-pretrain":
                final_model_sha = model_sha
                logger.info(
                    "Ejecutando suite de 20 prompts (10 ES + 10 EN) en Greedy y Muestreo..."
                )
                samples_report = evaluate_prompt_suite(
                    model,
                    tokenizer,
                    prompts_es=eval_cfg.prompts_es,
                    prompts_en=eval_cfg.prompts_en,
                    max_new_tokens=eval_cfg.max_new_tokens,
                    temperature=eval_cfg.sampling_temperature,
                    top_k=eval_cfg.sampling_top_k,
                    top_p=eval_cfg.sampling_top_p,
                    repetition_penalty=eval_cfg.sampling_repetition_penalty,
                    seed=args.seed,
                )
                (tracker.exp_dir / "samples_20.json").write_text(
                    json.dumps(samples_report, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

            del model
            gc.collect()

    (tracker.exp_dir / "progression.json").write_text(
        json.dumps(progression, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Ejecutando benchmarks técnicos de inferencia CPU y 100 generaciones...")
    tech_bench = run_technical_benchmarks(
        cfg.model,
        model_path=release_dir / "model.safetensors",
        expected_sha256=final_model_sha,
        tokenizer=tokenizer,
        prefill_lengths=eval_cfg.prefill_lengths,
        gen_tokens=eval_cfg.bench_gen_tokens,
        stability_runs=eval_cfg.stability_runs,
        stability_gen_tokens=eval_cfg.stability_gen_tokens,
        seed=args.seed,
    )
    (tracker.exp_dir / "tech_bench.json").write_text(
        json.dumps(tech_bench, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Evaluación objetiva de los 4 criterios de la Puerta CIRYN-1 Alpha (Plan Maestro §30.1)
    baseline = progression[0]
    final_eval = progression[-1]
    pretrain_manifest_path = (
        cfg.paths.experiments_dir
        / "EXP-06-PRETRAIN-SMALL-001"
        / "release_manifest_CIRYN-1-small-v0.5.0-pretrain.json"
    )
    has_drive_backup = False
    if pretrain_manifest_path.exists():
        pm = json.loads(pretrain_manifest_path.read_text(encoding="utf-8"))
        has_drive_backup = bool(
            pm.get("external_backup_drive", {}).get("release_model_drive_id")
        )

    ctrl_agg = samples_report["controlled_sampling"]["aggregates"]["overall"]
    ratio_es_en = float(final_eval["bilingual_gap"]["ppl_ratio_es_over_en"])

    c1 = int(final_eval["tokens_trained"]) >= 100_000_000
    c2 = (
        float(final_eval["test_es"]["ppl"]) < 0.05 * float(baseline["test_es"]["ppl"])
        and float(final_eval["test_en"]["ppl"]) < 0.05 * float(baseline["test_en"]["ppl"])
    )
    c3 = 0.50 <= ratio_es_en <= 1.50 and float(ctrl_agg["language_match_rate"]) >= 0.80
    c4 = (
        bool(final_model_sha)
        and has_drive_backup
        and int(tech_bench["stability_stress_test"]["failures"]) == 0
        and bool(tech_bench["kv_cache_comparison"]["exact_token_parity"])
    )

    alpha_gate = {
        "criterion_1_genuine_training_ge_100m": c1,
        "criterion_2_ppl_reduction_vs_random_es_en": c2,
        "criterion_3_multilingual_parity_and_legibility": c3,
        "criterion_4_reproducibility_security_backup_stability": c4,
        "alpha_gate_passed": all((c1, c2, c3, c4)),
        "recommendation_phase_08_sft": "GO" if all((c1, c2, c3, c4)) else "NO-GO",
    }

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": meta["git_commit"],
        "model_evaluated": "CIRYN-1-small-v0.5.0-pretrain",
        "model_sha256": final_model_sha,
        "parameters": cfg.model.expected_parameters(),
        "seed": args.seed,
        "eval_blocks_per_lang": eval_cfg.eval_blocks_per_lang,
        "progression_summary": [
            {
                "label": p["label"],
                "tokens_trained": p["tokens_trained"],
                "test_es_loss": p["test_es"]["loss"],
                "test_es_ppl": p["test_es"]["ppl"],
                "test_en_loss": p["test_en"]["loss"],
                "test_en_ppl": p["test_en"]["ppl"],
                "mean_ppl": p["bilingual_gap"]["mean_ppl"],
                "ppl_ratio_es_over_en": p["bilingual_gap"]["ppl_ratio_es_over_en"],
            }
            for p in progression
        ],
        "final_test_metrics": {
            "test_es": final_eval["test_es"],
            "test_en": final_eval["test_en"],
            "bilingual_gap": final_eval["bilingual_gap"],
            "ppl_reduction_factor_es": round(
                float(baseline["test_es"]["ppl"]) / float(final_eval["test_es"]["ppl"]), 2
            ),
            "ppl_reduction_factor_en": round(
                float(baseline["test_en"]["ppl"]) / float(final_eval["test_en"]["ppl"]), 2
            ),
        },
        "generation_aggregates": {
            "greedy": samples_report["greedy"]["aggregates"],
            "controlled_sampling": samples_report["controlled_sampling"]["aggregates"],
        },
        "tech_bench": tech_bench,
        "alpha_gate": alpha_gate,
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
