"""Checkpointing atómico dual (.safetensors + estado de reanudación) con SHA-256."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from ciryn.model.transformer import CIRYNTransformer
from ciryn.training.dataset import EpochWindowSampler
from ciryn.utils.integrity import verify_file_sha256

STEP_DIR_PATTERN = re.compile(r"^step_(\d{8})$")
LATEST_POINTER_FILENAME = "latest_checkpoint.txt"
CHECKPOINT_FORMAT = "ciryn_ckpt_v2"
READABLE_FORMATS = ("ciryn_ckpt_v1", CHECKPOINT_FORMAT)

_LOGGER = logging.getLogger("ciryn.train.checkpoint")


def compute_file_sha256(path: Path) -> str:
    """Calcula el digest SHA-256 en streaming para archivos arbitrariamente grandes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Escribe un archivo de texto atómicamente vía `.tmp` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid4().hex[:8]}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_swap_dir(tmp_dir: Path, target_dir: Path) -> None:
    """Reemplaza o publica un directorio de checkpoint de forma segura en Windows y POSIX."""
    if not target_dir.exists():
        tmp_dir.rename(target_dir)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.old.{uuid4().hex[:8]}"
    target_dir.rename(backup_dir)
    try:
        tmp_dir.rename(target_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.rename(target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


@dataclass(frozen=True)
class TrainingState:
    """Estado lógico restaurado desde un checkpoint de entrenamiento."""

    global_step: int
    tokens_seen: int
    best_val_loss: float
    experiment_id: str
    elapsed_train_seconds: float
    skipped_steps: int = 0
    extra_state: dict[str, Any] | None = None  # estado propio del SFT; el resto no lo usa


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadatos verificados de un guardado de checkpoint."""

    path: Path
    global_step: int
    total_bytes: int
    save_seconds: float
    checksums: dict[str, str]


def save_training_checkpoint(
    checkpoint_root: Path,
    *,
    model: CIRYNTransformer,
    optimizer: torch.optim.Optimizer,
    sampler_rng: np.random.Generator,
    state: TrainingState,
    config_resolved: dict[str, Any],
    dirname: str | None = None,
    update_latest_pointer: bool = True,
    scaler: torch.amp.GradScaler | None = None,
    sampler: EpochWindowSampler | None = None,
    cuda_rng_states: list[torch.Tensor] | None = None,
) -> CheckpointInfo:
    """Guarda atómicamente pesos `.safetensors`, estado completo RNG/AdamW y SHA-256.

    En GPU guarda también GradScaler, la posición en los datos y el RNG CUDA de cada proceso
    (`cuda_rng_states`, en orden de `rank`). Con varios procesos solo debe llamarla `rank == 0`.

    Nota de seguridad (Regla 12):
    - `model.safetensors` es el artefacto portable seguro sin serialización pickle.
    - `trainer_state.pt` almacena exclusivamente estado interno de reanudación local
      (momentos AdamW y generadores RNG) y siempre se verifica contra `checksums.json`
      antes de cargarse.
    """
    t0 = time.perf_counter()
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    target_name = dirname if dirname is not None else f"step_{state.global_step:08d}"
    target_dir = checkpoint_root / target_name
    tmp_dir = checkpoint_root / f".{target_name}.tmp.{os.getpid()}.{uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        model_path = tmp_dir / "model.safetensors"
        model_sha = model.save_safetensors(
            model_path,
            extra_metadata={
                "global_step": str(state.global_step),
                "tokens_seen": str(state.tokens_seen),
                "experiment_id": state.experiment_id,
            },
        )

        trainer_state_path = tmp_dir / "trainer_state.pt"
        trainer_payload: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT,
            "saved_at_utc": datetime.now(UTC).isoformat(),
            "global_step": state.global_step,
            "tokens_seen": state.tokens_seen,
            "best_val_loss": state.best_val_loss,
            "experiment_id": state.experiment_id,
            "elapsed_train_seconds": state.elapsed_train_seconds,
            "skipped_steps": state.skipped_steps,
            "extra_state": state.extra_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else {},
            "sampler_state": sampler.state_dict() if sampler is not None else None,
            "rng_states": {
                "python": random.getstate(),
                "numpy_legacy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "sampler_bit_generator": sampler_rng.bit_generator.state,
                "cuda": cuda_rng_states,
            },
        }
        torch.save(trainer_payload, trainer_state_path)
        trainer_sha = compute_file_sha256(trainer_state_path)

        config_path = tmp_dir / "config_resolved.json"
        config_text = json.dumps(config_resolved, indent=2, sort_keys=True, ensure_ascii=False)
        config_path.write_text(config_text, encoding="utf-8", newline="\n")
        config_sha = compute_file_sha256(config_path)

        checksums = {
            "model.safetensors": model_sha,
            "trainer_state.pt": trainer_sha,
            "config_resolved.json": config_sha,
        }
        checksum_path = tmp_dir / "checksums.json"
        checksum_path.write_text(
            json.dumps(checksums, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )

        total_bytes = sum(p.stat().st_size for p in tmp_dir.iterdir() if p.is_file())
        _atomic_swap_dir(tmp_dir, target_dir)

        if update_latest_pointer:
            _atomic_write_text(checkpoint_root / LATEST_POINTER_FILENAME, f"{target_name}\n")

        elapsed = time.perf_counter() - t0
        return CheckpointInfo(
            path=target_dir,
            global_step=state.global_step,
            total_bytes=total_bytes,
            save_seconds=elapsed,
            checksums=checksums,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def verify_checkpoint_integrity(checkpoint_dir: Path) -> dict[str, str]:
    """Verifica el SHA-256 de todos los archivos del checkpoint; falla ante 1 byte alterado."""
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Directorio de checkpoint no encontrado: {checkpoint_dir}")
    checksum_path = checkpoint_dir / "checksums.json"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Falta checksums.json en checkpoint: {checkpoint_dir}")

    expected: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
    for required in ("model.safetensors", "trainer_state.pt", "config_resolved.json"):
        if required not in expected:
            raise ValueError(f"checksums.json incompleto en {checkpoint_dir}: falta {required}")

    for filename, expected_hash in expected.items():
        file_path = checkpoint_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Archivo listado en checksums.json ausente: {file_path}"
            )
        if not verify_file_sha256(file_path, expected_hash):
            raise ValueError(
                f"Corrupción detectada en checkpoint ({filename}): "
                f"esperado {expected_hash}, obtenido {compute_file_sha256(file_path)}."
            )
    return expected


def load_training_checkpoint(
    checkpoint_dir: Path,
    *,
    model: CIRYNTransformer,
    optimizer: torch.optim.Optimizer | None = None,
    sampler_rng: np.random.Generator | None = None,
    verify_checksums: bool = True,
    scaler: torch.amp.GradScaler | None = None,
    sampler: EpochWindowSampler | None = None,
    rank: int = 0,
) -> TrainingState:
    """Restaura pesos, optimizador y todos los generadores RNG tras validar integridad.

    Solo lee de `checkpoint_dir`, que puede ser de solo lectura. Acepta checkpoints v1.
    """
    expected_hashes: dict[str, str] | None = None
    if verify_checksums:
        expected_hashes = verify_checkpoint_integrity(checkpoint_dir)

    model_sha = expected_hashes.get("model.safetensors") if expected_hashes else None
    model.load_safetensors(
        checkpoint_dir / "model.safetensors",
        device="cpu",
        expected_sha256=model_sha,
    )

    state_path = checkpoint_dir / "trainer_state.pt"
    payload: dict[str, Any] = torch.load(state_path, map_location="cpu", weights_only=False)
    if payload.get("format_version") not in READABLE_FORMATS:
        raise ValueError(f"Formato de checkpoint no soportado: {payload.get('format_version')!r}")

    sampler_state = payload.get("sampler_state")
    if sampler is not None:
        if sampler_state is None:
            raise ValueError(
                "El checkpoint no guarda la posición en los datos: no se puede reanudar con "
                "sampler_mode='sequential_epoch'."
            )
        sampler.load_state_dict(sampler_state)
    elif sampler_rng is not None and sampler_state is not None:
        raise ValueError(
            "El checkpoint usó sampler_mode='sequential_epoch' y esta sesión usa 'random'."
        )

    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if scaler is not None and scaler.is_enabled():
        scaler_state = payload.get("scaler_state_dict")
        if scaler_state:
            scaler.load_state_dict(scaler_state)
        else:
            _LOGGER.warning("El checkpoint no tiene estado de GradScaler: se usa la escala inicial")

    rng_states: dict[str, Any] = payload["rng_states"]
    random.setstate(rng_states["python"])
    np.random.set_state(rng_states["numpy_legacy"])
    torch_rng = rng_states["torch"]
    if not isinstance(torch_rng, torch.Tensor):
        raise ValueError("Estado RNG de PyTorch inválido en trainer_state.pt")
    torch.set_rng_state(torch_rng.to(dtype=torch.uint8, device="cpu"))

    if sampler_rng is not None:
        sampler_rng.bit_generator.state = rng_states["sampler_bit_generator"]

    cuda_rng = rng_states.get("cuda")
    if cuda_rng and rank < len(cuda_rng) and next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(cuda_rng[rank])

    return TrainingState(
        global_step=int(payload["global_step"]),
        tokens_seen=int(payload["tokens_seen"]),
        best_val_loss=float(payload["best_val_loss"]),
        experiment_id=str(payload["experiment_id"]),
        elapsed_train_seconds=float(payload.get("elapsed_train_seconds", 0.0)),
        skipped_steps=int(payload.get("skipped_steps", 0)),
        extra_state=payload.get("extra_state"),
    )


def _checkpoint_or_latest(path: Path) -> Path:
    """Acepta un checkpoint o la carpeta que contiene varios; en ese caso, usa el último."""
    if not (path / "checksums.json").exists() and (
        (path / LATEST_POINTER_FILENAME).exists() or list_step_checkpoints(path)
    ):
        return resolve_checkpoint_path(path, "latest")
    return path


def resolve_checkpoint_path(checkpoint_root: Path, resume_spec: str) -> Path:
    """Resuelve `'latest'`, `'best'` o una ruta a un checkpoint o a una carpeta de checkpoints."""
    normalized = resume_spec.strip()
    if normalized == "best":
        best_dir = checkpoint_root / "best"
        if not best_dir.is_dir():
            raise FileNotFoundError(f"No existe checkpoint 'best' en {checkpoint_root}")
        return best_dir

    if normalized == "latest":
        pointer = checkpoint_root / LATEST_POINTER_FILENAME
        if pointer.exists():
            target_name = pointer.read_text(encoding="utf-8").strip()
            candidate = checkpoint_root / target_name
            if candidate.is_dir():
                return candidate
        step_dirs = list_step_checkpoints(checkpoint_root)
        if not step_dirs:
            raise FileNotFoundError(f"No hay checkpoints 'step_*' en {checkpoint_root}")
        return step_dirs[-1][1]

    explicit = Path(normalized)
    if explicit.is_dir():
        return _checkpoint_or_latest(explicit.resolve())
    relative = checkpoint_root / normalized
    if relative.is_dir():
        return _checkpoint_or_latest(relative.resolve())
    raise FileNotFoundError(f"Checkpoint no encontrado para --resume={resume_spec!r}")


def list_step_checkpoints(checkpoint_root: Path) -> list[tuple[int, Path]]:
    """Lista los directorios `step_XXXXXXXX` ordenados ascendentemente por número de paso."""
    if not checkpoint_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in checkpoint_root.iterdir():
        if not entry.is_dir():
            continue
        match = STEP_DIR_PATTERN.match(entry.name)
        if match is not None:
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def prune_old_checkpoints(
    checkpoint_root: Path,
    *,
    keep_last_k: int,
    protected_steps: set[int] | None = None,
) -> list[Path]:
    """Elimina checkpoints `step_*` antiguos protegiendo siempre `best/` y los hitos."""
    if keep_last_k < 1:
        raise ValueError(f"keep_last_k debe ser >= 1, se recibió: {keep_last_k}")

    protected = protected_steps or set()
    step_dirs = list_step_checkpoints(checkpoint_root)
    if len(step_dirs) <= keep_last_k:
        return []

    keep_recent = {step for step, _ in step_dirs[-keep_last_k:]}
    removed: list[Path] = []
    for step, path in step_dirs:
        if step in keep_recent or step in protected:
            continue
        shutil.rmtree(path)
        removed.append(path)
    return removed
