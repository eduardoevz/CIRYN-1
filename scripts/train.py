"""CLI reproducible de entrenamiento y reanudación para CIRYN-1, en CPU o en GPU con DDP."""

from __future__ import annotations

import argparse
import json
import logging
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import (
    DEFAULT_STOP_FILENAME,
    CIRYNTrainer,
    ExperimentTracker,
    MemmapDataset,
    SessionLock,
    TrainingRuntime,
    WindowsSleepInhibitor,
    compute_file_sha256,
    resolve_checkpoint_path,
)
from ciryn.utils import configure_cpu_threads, configure_logging, set_global_seed


def _resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else (repo_root / candidate).resolve()


def _load_verified_release_weights(model: CIRYNTransformer, release_dir: Path) -> str:
    """Verifica SHA-256 de un release inmutable `.safetensors` y carga sus pesos."""
    checksums_path = release_dir / "checksums.json"
    if not checksums_path.exists():
        raise FileNotFoundError(f"Falta checksums.json en release origen: {release_dir}")
    expected: dict[str, str] = json.loads(checksums_path.read_text(encoding="utf-8"))
    for filename, expected_sha in expected.items():
        fpath = release_dir / filename
        if not fpath.exists():
            raise FileNotFoundError(f"Archivo listado en checksums.json ausente: {fpath}")
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Corrupción SHA-256 en release origen {release_dir.name}/{filename}: "
                f"esperado {expected_sha}, obtenido {actual_sha}."
            )
    model_sha = expected.get("model.safetensors")
    if not model_sha:
        raise ValueError(f"checksums.json en {release_dir} no contiene 'model.safetensors'.")
    model.load_safetensors(
        release_dir / "model.safetensors",
        device="cpu",
        expected_sha256=model_sha,
    )
    return model_sha


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Entrenamiento reproducible de CIRYN-1 en CPU, o en GPU con torchrun."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Ruta a la configuración base YAML.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Ruta al perfil arquitectónico del modelo (ej. configs/model/micro_7m.yaml).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Ruta al perfil YAML de entrenamiento (ej. configs/train/smoke_micro.yaml).",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=f"EXP-05-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}",
        help="Identificador único del experimento (Regla 9).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Reanuda desde 'latest', 'best', un checkpoint o una carpeta de checkpoints (usa el "
            "último). La ruta puede ser de solo lectura, como /kaggle/input/."
        ),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Carpeta donde se escriben los checkpoints de los experimentos.",
    )
    parser.add_argument(
        "--tokenized-dir",
        type=Path,
        default=None,
        help="Carpeta con train.bin, val_es.bin y val_en.bin; reemplaza las de la configuración.",
    )
    parser.add_argument(
        "--init-from-release",
        type=Path,
        default=None,
        help=(
            "Inicializa pesos desde un release `.safetensors` inmutable (solo paso 0; "
            "se ignora si se pasa --resume)."
        ),
    )
    parser.add_argument(
        "--max-session-steps",
        type=int,
        default=None,
        help="Tope opcional de pasos de optimización para esta sesión.",
    )
    parser.add_argument(
        "--max-session-minutes",
        type=float,
        default=None,
        help="Tope opcional de minutos de reloj para esta sesión (seguridad térmica).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Sobreescribe el número de hilos CPU de PyTorch.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sobreescribe la semilla global de reproducibilidad.",
    )
    parser.add_argument(
        "--require-clean-git",
        action="store_true",
        help="Corrida oficial: se niega a entrenar si hay cambios sin confirmar en Git.",
    )
    parser.add_argument(
        "--no-diagnostic-samples",
        action="store_true",
        help="Omite la generación de muestras diagnósticas al terminar la sesión.",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Ruta opcional de archivo bandera para parada segura sin corrupción.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    base_cfg_path = _resolve_path(repo_root, args.base_config)
    model_cfg_path = _resolve_path(repo_root, args.model_config)
    train_cfg_path = _resolve_path(repo_root, args.config)

    cfg = load_project_config(
        base_cfg_path,
        override_paths=(model_cfg_path, train_cfg_path),
        env_file=repo_root / ".env",
        resolve_root=repo_root,
    )
    if cfg.model is None or cfg.training is None:
        raise ValueError("Se requieren secciones válidas 'model' y 'training' en los YAML.")

    seed = args.seed if args.seed is not None else cfg.project.seed
    runtime = TrainingRuntime.from_config(cfg.hardware)
    grad_accum_steps = cfg.training.resolve_grad_accum_steps(runtime.world_size)
    req_threads = args.threads if args.threads is not None else cfg.hardware.num_threads
    active_threads = configure_cpu_threads(req_threads)
    set_global_seed(seed)

    log_file = cfg.paths.logs_dir / f"{args.experiment_id}.jsonl"
    logger = configure_logging(
        name="ciryn.train",
        level=logging.INFO if runtime.is_main else logging.WARNING,
        log_file=log_file if runtime.is_main else None,
    )
    logger.info(
        "Iniciando %s | modelo=%s | %s %s x%d | T=%d B=%d accum=%d | threads=%d | seed=%d",
        args.experiment_id,
        cfg.model.name,
        runtime.device.type,
        "FP16" if runtime.use_fp16 else "FP32",
        runtime.world_size,
        cfg.training.seq_len,
        cfg.training.micro_batch_size,
        grad_accum_steps,
        active_threads,
        seed,
    )

    if cfg.hardware.dtype == "float16" and not runtime.use_fp16:
        logger.warning("No hay GPU: device='auto' entrena en CPU con FP32.")

    tokenized_dir = _resolve_path(repo_root, args.tokenized_dir or cfg.training.tokenized_dir)
    eval_tokenized_dir = (
        _resolve_path(repo_root, cfg.training.eval_tokenized_dir)
        if cfg.training.eval_tokenized_dir is not None and args.tokenized_dir is None
        else tokenized_dir
    )
    tokenizer_dir = _resolve_path(repo_root, cfg.training.tokenizer_dir)
    checkpoint_base = (
        _resolve_path(repo_root, args.checkpoint_root)
        if args.checkpoint_root is not None
        else cfg.paths.checkpoint_dir
    )
    checkpoint_root = checkpoint_base / args.experiment_id
    stop_file = (
        _resolve_path(repo_root, args.stop_file)
        if args.stop_file is not None
        else checkpoint_root / DEFAULT_STOP_FILENAME
    )

    tokenizer: CIRYNTokenizer | None = None
    if not args.no_diagnostic_samples and tokenizer_dir.exists():
        tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir, verify_checksum=True)

    train_cfg = cfg.training
    if args.no_diagnostic_samples:
        train_cfg = train_cfg.model_copy(update={"diagnostic_max_new_tokens": 0})

    init_release_arg = args.init_from_release or train_cfg.init_from_release
    init_release_dir = (
        _resolve_path(repo_root, init_release_arg) if init_release_arg is not None else None
    )

    model = CIRYNTransformer(cfg.model)
    init_model_sha: str | None = None
    if args.resume is None and init_release_dir is not None:
        init_model_sha = _load_verified_release_weights(model, init_release_dir)
        logger.info(
            "Pesos inicializados desde release inmutable %s (SHA-256=%s...)",
            init_release_dir.name,
            init_model_sha[:16],
        )

    config_resolved: dict[str, Any] = cfg.model_dump(mode="json")
    config_resolved["effective_runtime"] = {
        "experiment_id": args.experiment_id,
        "seed": seed,
        "active_threads": active_threads,
        "resume_arg": args.resume,
        "init_from_release": str(init_release_dir) if init_release_dir is not None else None,
        "init_model_sha256": init_model_sha,
        "device": runtime.device.type,
        "dtype": "float16" if runtime.use_fp16 else "float32",
        "world_size": runtime.world_size,
        "grad_accum_steps": grad_accum_steps,
        "tokenized_dir_arg": str(args.tokenized_dir) if args.tokenized_dir is not None else None,
        "max_session_steps": args.max_session_steps,
        "max_session_minutes": args.max_session_minutes,
        "model_config_file": str(args.model_config),
        "train_config_file": str(args.config),
    }

    tracker = ExperimentTracker(
        cfg.paths.experiments_dir,
        args.experiment_id,
        repo_root=repo_root,
        allow_dirty=not args.require_clean_git,
    )

    eff_minutes = (
        args.max_session_minutes
        if args.max_session_minutes is not None
        else train_cfg.max_session_minutes
    )

    with ExitStack() as stack:
        if runtime.is_main:
            stack.enter_context(
                SessionLock(
                    checkpoint_root,
                    experiment_id=args.experiment_id,
                    max_session_minutes=eff_minutes,
                    threads=active_threads,
                )
            )
            stack.enter_context(WindowsSleepInhibitor())
        train_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "train.bin", seq_len=train_cfg.seq_len)
        )
        val_es_path = eval_tokenized_dir / "val_es.bin"
        val_en_path = eval_tokenized_dir / "val_en.bin"
        val_es_ds = (
            stack.enter_context(MemmapDataset(val_es_path, seq_len=train_cfg.seq_len))
            if val_es_path.exists()
            else None
        )
        val_en_ds = (
            stack.enter_context(MemmapDataset(val_en_path, seq_len=train_cfg.seq_len))
            if val_en_path.exists()
            else None
        )

        trainer = CIRYNTrainer(
            model=model,
            train_cfg=train_cfg,
            hw_cfg=cfg.hardware,
            train_ds=train_ds,
            val_es_ds=val_es_ds,
            val_en_ds=val_en_ds,
            checkpoint_root=checkpoint_root,
            tracker=tracker,
            config_resolved=config_resolved,
            seed=seed,
            tokenizer=tokenizer,
            stop_file=stop_file,
            logger=logger,
            runtime=runtime,
        )

        if args.resume is not None:
            ckpt_dir = resolve_checkpoint_path(checkpoint_root, args.resume)
            trainer.resume_from(ckpt_dir, verify_checksums=True)

        summary = trainer.train(
            max_session_steps=args.max_session_steps,
            max_session_minutes=args.max_session_minutes,
        )

    runtime.close()
    if runtime.is_main:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
