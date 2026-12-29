"""CLI reproducible para entrenamiento SFT conversacional y exportación de release (Fase 08)."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.data.sft_dataset import SFTDataset
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import (
    DEFAULT_STOP_FILENAME,
    CIRYNSFTTrainer,
    ExperimentTracker,
    MemmapDataset,
    SessionLock,
    WindowsSleepInhibitor,
    compute_file_sha256,
    resolve_checkpoint_path,
    verify_checkpoint_integrity,
)
from ciryn.utils import configure_cpu_threads, configure_logging, set_global_seed


def _export_sft_release(
    *,
    best_ckpt_dir: Path,
    release_dir: Path,
    release_version: str,
    model_cfg: Any,
    summary: dict[str, Any],
    init_checkpoint_name: str,
    init_model_sha: str,
    exp_dir: Path,
) -> dict[str, Any]:
    """Exporta release limpio `.safetensors` desde `best/` sin alterar pesos Alpha originales."""
    verify_checkpoint_integrity(best_ckpt_dir)
    best_checks = json.loads((best_ckpt_dir / "checksums.json").read_text(encoding="utf-8"))

    model = CIRYNTransformer(model_cfg)
    model.load_safetensors(
        best_ckpt_dir / "model.safetensors",
        device="cpu",
        expected_sha256=best_checks["model.safetensors"],
    )

    release_dir.mkdir(parents=True, exist_ok=True)
    rel_model = release_dir / "model.safetensors"
    rel_sha = model.save_safetensors(
        rel_model,
        extra_metadata={
            "release_version": release_version,
            "stage": "sft",
            "experiment_id": str(summary["experiment_id"]),
            "init_alpha_sha256": init_model_sha,
            "best_step": str(summary["best_step"]),
            "val_sft_mean_loss": str(summary["best_eval"]["val_sft_mean_loss"]),
        },
    )
    rel_cfg = release_dir / "config_resolved.json"
    rel_cfg.write_text(
        (best_ckpt_dir / "config_resolved.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    manifest = {
        "release_version": release_version,
        "stage": "sft",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "experiment_id": summary["experiment_id"],
        "init_checkpoint": init_checkpoint_name,
        "init_model_sha256": init_model_sha,
        "git_commit": summary["git_commit"],
        "model_name": model_cfg.name,
        "parameters": model_cfg.expected_parameters(),
        "best_step": summary["best_step"],
        "best_eval": summary["best_eval"],
        "artifacts": {
            "model_safetensors_bytes": rel_model.stat().st_size,
            "model_safetensors_sha256": rel_sha,
            "config_resolved_sha256": compute_file_sha256(rel_cfg),
        },
    }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
    rel_manifest = release_dir / "manifest.json"
    rel_manifest.write_text(manifest_text, encoding="utf-8")
    (exp_dir / f"release_manifest_{release_version}.json").write_text(
        manifest_text, encoding="utf-8"
    )

    checksums = {
        "model.safetensors": rel_sha,
        "config_resolved.json": compute_file_sha256(rel_cfg),
        "manifest.json": compute_file_sha256(rel_manifest),
    }
    (release_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento SFT bilingüe CIRYN-1 (Fase 08).")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_small_v1.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-08-SFT-SMALL-001")
    parser.add_argument("--release-version", type=str, default="CIRYN-1-small-v0.6.0-sft")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-max", type=float, default=None)
    parser.add_argument("--replay-ratio", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Reanuda desde 'latest', 'best', un checkpoint o una carpeta de checkpoints propios. "
            "La ruta puede ser de solo lectura, como /kaggle/input/."
        ),
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    cfg = cfg.model_copy(
        update={"hardware": cfg.hardware.model_copy(update={"device": args.device})}
    )
    assert cfg.model is not None and cfg.sft is not None
    sft_cfg = cfg.sft

    updates: dict[str, Any] = {}
    if args.lr_max is not None:
        updates["lr_max"] = args.lr_max
        updates["lr_min"] = min(sft_cfg.lr_min, args.lr_max * 0.1)
    if args.replay_ratio is not None:
        updates["pretrain_replay_ratio"] = args.replay_ratio
    if args.epochs is not None:
        updates["epochs"] = args.epochs
    if updates:
        sft_cfg = sft_cfg.model_copy(update=updates)

    active_threads = configure_cpu_threads(args.threads)
    set_global_seed(args.seed)
    logger = configure_logging(
        name="ciryn.train_sft",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    tokenizer = CIRYNTokenizer.from_dir(
        (repo / sft_cfg.tokenizer_dir).resolve(), verify_checksum=True
    )

    init_dir = (repo / sft_cfg.init_checkpoint_dir).resolve()
    init_checks = json.loads((init_dir / "checksums.json").read_text(encoding="utf-8"))
    init_model_sha = str(init_checks["model.safetensors"])

    model = CIRYNTransformer(cfg.model)
    model.load_safetensors(
        init_dir / "model.safetensors",
        device="cpu",
        expected_sha256=init_model_sha,
    )
    logger.info(
        "Pesos base Alpha cargados y verificados (%s, SHA256=%s...)",
        init_dir.name,
        init_model_sha[:16],
    )

    sft_dir = (repo / sft_cfg.sft_data_dir).resolve()
    train_ds = SFTDataset.from_jsonl(
        sft_dir / "train.jsonl", tokenizer, max_seq_len=sft_cfg.seq_len
    )
    val_sft_es = SFTDataset.from_jsonl(
        sft_dir / "val_es.jsonl", tokenizer, max_seq_len=sft_cfg.seq_len
    )
    val_sft_en = SFTDataset.from_jsonl(
        sft_dir / "val_en.jsonl", tokenizer, max_seq_len=sft_cfg.seq_len
    )
    logger.info(
        "Datasets SFT cargados | train=%d (%d tok, %d sup) | val_es=%d | val_en=%d",
        len(train_ds),
        train_ds.total_tokens,
        train_ds.total_supervised_tokens,
        len(val_sft_es),
        len(val_sft_en),
    )

    checkpoint_root = cfg.paths.checkpoint_dir / args.experiment_id
    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    config_resolved = {
        **cfg.model_dump(mode="json"),
        "sft": sft_cfg.model_dump(mode="json"),
        "effective_runtime": {
            "experiment_id": args.experiment_id,
            "release_version": args.release_version,
            "init_model_sha256": init_model_sha,
            "active_threads": active_threads,
            "seed": args.seed,
            "device": args.device,
            "resume_arg": args.resume,
        },
    }

    pretrain_dir = (repo / sft_cfg.pretrain_tokenized_dir).resolve()
    with (
        SessionLock(
            checkpoint_root,
            experiment_id=args.experiment_id,
            max_session_minutes=sft_cfg.max_session_minutes,
            threads=active_threads,
        ),
        WindowsSleepInhibitor(),
        ExitStack() as stack,
    ):
        val_pre_es = stack.enter_context(
            MemmapDataset(pretrain_dir / "val_es.bin", seq_len=sft_cfg.seq_len)
        )
        val_pre_en = stack.enter_context(
            MemmapDataset(pretrain_dir / "val_en.bin", seq_len=sft_cfg.seq_len)
        )
        replay_ds = (
            stack.enter_context(MemmapDataset(pretrain_dir / "train.bin", seq_len=sft_cfg.seq_len))
            if sft_cfg.pretrain_replay_ratio > 0.0
            else None
        )

        trainer = CIRYNSFTTrainer(
            model=model,
            sft_cfg=sft_cfg,
            hw_cfg=cfg.hardware,
            train_ds=train_ds,
            val_sft_es=val_sft_es,
            val_sft_en=val_sft_en,
            val_pretrain_es=val_pre_es,
            val_pretrain_en=val_pre_en,
            pretrain_replay_ds=replay_ds,
            checkpoint_root=checkpoint_root,
            tracker=tracker,
            config_resolved=config_resolved,
            seed=args.seed,
            stop_file=checkpoint_root / DEFAULT_STOP_FILENAME,
            logger=logger,
        )
        if args.resume is not None:
            trainer.resume_from(resolve_checkpoint_path(checkpoint_root, args.resume))
        summary = trainer.train(max_steps_override=args.max_steps)

    # Confirmar inmutabilidad absoluta de los pesos Alpha originales (Regla 17)
    assert compute_file_sha256(init_dir / "model.safetensors") == init_model_sha

    if summary["best_step"] == 0 or summary["global_step"] < summary["total_planned_steps"]:
        logger.warning(
            "No se exporta release: estado=%s, paso %d/%d, best_step=%d",
            summary["stop_reason"],
            summary["global_step"],
            summary["total_planned_steps"],
            summary["best_step"],
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    release_dir = cfg.paths.checkpoint_dir / "releases" / args.release_version
    release_manifest = _export_sft_release(
        best_ckpt_dir=checkpoint_root / "best",
        release_dir=release_dir,
        release_version=args.release_version,
        model_cfg=cfg.model,
        summary=summary,
        init_checkpoint_name=init_dir.name,
        init_model_sha=init_model_sha,
        exp_dir=tracker.exp_dir,
    )
    summary["exported_release"] = release_manifest
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
