"""Evaluación comparativa Base (Alpha) vs SFT sobre `CIRYN-Eval-Chat-v1` (80 prompts)."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from pathlib import Path

from ciryn.config import load_project_config
from ciryn.evaluation import evaluate_chat_suite, load_chat_eval_suite
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def _load_release_model(model_cfg: object, release_dir: Path) -> tuple[CIRYNTransformer, str]:
    checks = json.loads((release_dir / "checksums.json").read_text(encoding="utf-8"))
    expected_sha = str(checks["model.safetensors"])
    model_path = release_dir / "model.safetensors"
    actual_sha = compute_file_sha256(model_path)
    if actual_sha != expected_sha:
        raise ValueError(f"Corrupción en {model_path}: {actual_sha} != {expected_sha}")
    model = CIRYNTransformer(model_cfg)  # type: ignore[arg-type]
    model.load_safetensors(model_path, device="cpu", expected_sha256=expected_sha)
    model.eval()
    return model, expected_sha


def main() -> int:
    parser = argparse.ArgumentParser(description="Evalúa CIRYN-Eval-Chat-v1 (Base vs SFT).")
    parser.add_argument("--experiment-id", type=str, default="EXP-08-EVAL-CHAT-001")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--chat-eval", type=Path, default=Path("configs/eval/chat_eval_v1.yaml"))
    parser.add_argument(
        "--base-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.5.0-alpha"),
    )
    parser.add_argument(
        "--sft-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.6.0-sft"),
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None

    configure_cpu_threads(args.threads)
    set_global_seed(42)
    logger = configure_logging(
        name="ciryn.evaluate_chat",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    tokenizer = CIRYNTokenizer.from_dir(
        (repo / "artifacts" / "tokenizer" / "ciryn_tok_v1").resolve(),
        verify_checksum=True,
    )
    suite = load_chat_eval_suite((repo / args.chat_eval).resolve())

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    meta = tracker.record_metadata(
        {
            "experiment_id": args.experiment_id,
            "chat_eval": str(args.chat_eval),
            "base_release": str(args.base_release),
            "sft_release": str(args.sft_release),
            "num_prompts": len(suite["prompts"]),
        }
    )

    base_dir = (repo / args.base_release).resolve()
    logger.info("Evaluando modelo BASE (%s) en %d prompts...", base_dir.name, len(suite["prompts"]))
    base_model, base_sha = _load_release_model(cfg.model, base_dir)
    base_report = evaluate_chat_suite(base_model, tokenizer, suite, model_label=base_dir.name)
    del base_model
    gc.collect()

    sft_dir = (repo / args.sft_release).resolve()
    logger.info("Evaluando modelo SFT (%s) en %d prompts...", sft_dir.name, len(suite["prompts"]))
    sft_model, sft_sha = _load_release_model(cfg.model, sft_dir)
    sft_report = evaluate_chat_suite(sft_model, tokenizer, suite, model_label=sft_dir.name)
    del sft_model
    gc.collect()

    full_results = {"base": base_report, "sft": sft_report}
    (tracker.exp_dir / "chat_eval_results.json").write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": meta["git_commit"],
        "suite_version": suite.get("version", "1.0.0"),
        "num_prompts": len(suite["prompts"]),
        "base_model": {
            "name": base_dir.name,
            "sha256": base_sha,
            "overall": base_report["overall"],
            "by_language": base_report["by_language"],
            "by_category": base_report["by_category"],
        },
        "sft_model": {
            "name": sft_dir.name,
            "sha256": sft_sha,
            "overall": sft_report["overall"],
            "by_language": sft_report["by_language"],
            "by_category": sft_report["by_category"],
        },
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
