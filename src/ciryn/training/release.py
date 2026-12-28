"""Exporta un checkpoint de entrenamiento a un release inmutable y lo verifica (Regla 17).

Un checkpoint (`step_XXXXXXXX/`) trae `model.safetensors`, `trainer_state.pt` (momentos de
AdamW, GradScaler y RNG, solo para reanudar), `config_resolved.json` y `checksums.json`. El
release conserva únicamente lo necesario para inferencia y SFT:

- `model.safetensors`: copia exacta byte a byte del checkpoint (misma huella SHA-256), para
  que el release se pueda rastrear hasta el hito respaldado.
- `config_resolved.json`: copia exacta del checkpoint.
- `manifest.json` y `checksums.json`: nuevos, escritos en LF.

La carpeta se arma en un directorio temporal y se publica con `os.replace`; si el release ya
existe, la exportación se rechaza para no sobrescribir pesos publicados.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import torch.nn.functional as F

from ciryn.config.schema import ModelConfig
from ciryn.model.transformer import CIRYNTransformer
from ciryn.training.checkpoint import compute_file_sha256, verify_checkpoint_integrity

# CIRYN-1-<variante>-v<MAJOR>.<MINOR>.<PATCH>-<etapa> (Regla 17)
RELEASE_NAME_PATTERN = re.compile(
    r"^CIRYN-1-(?P<variant>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
    r"-v(?P<version>\d+\.\d+\.\d+)-(?P<stage>[a-z0-9]+)$"
)

DEFAULT_VERIFY_PROMPTS: tuple[str, ...] = (
    "La fotosíntesis es un proceso biológico mediante el cual las plantas",
    "Photosynthesis is a biological process through which green plants",
)


@dataclass(frozen=True)
class ReleaseName:
    """Partes de un nombre de release válido según la Regla 17."""

    full: str
    variant: str
    version: str
    stage: str


def parse_release_name(name: str) -> ReleaseName:
    """Valida `name` contra la Regla 17 y devuelve sus partes."""
    match = RELEASE_NAME_PATTERN.match(name)
    if match is None:
        raise ValueError(
            f"Nombre de release inválido: {name!r}. Formato esperado: "
            "CIRYN-1-<variante>-v<MAJOR>.<MINOR>.<PATCH>-<etapa> (Regla 17)."
        )
    return ReleaseName(
        full=name,
        variant=match["variant"],
        version=match["version"],
        stage=match["stage"],
    )


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Lee la cabecera de un `.safetensors` sin cargar los tensores: `(tensores, metadatos)`."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Cabecera safetensors truncada en {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header: dict[str, Any] = json.loads(fh.read(header_len))
    metadata = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    return header, metadata


def _write_json_lf(path: Path, payload: dict[str, Any], *, sort_keys: bool = False) -> None:
    text = json.dumps(payload, indent=2, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _check_weights_only(
    model_path: Path, model_cfg: ModelConfig
) -> tuple[dict[str, str], dict[str, int]]:
    """Comprueba que el archivo trae solo los pesos del modelo descrito por `model_cfg`."""
    tensors, metadata = read_safetensors_header(model_path)
    numel = sum(math.prod(int(d) for d in info["shape"]) for info in tensors.values())
    expected = model_cfg.expected_parameters()
    if numel != expected:
        raise ValueError(
            f"{model_path.name} tiene {numel:,} elementos; el modelo {model_cfg.name} "
            f"tiene {expected:,} parámetros. No es un archivo solo de pesos."
        )
    if metadata.get("model_name") not in (None, model_cfg.name):
        raise ValueError(
            f"{model_path.name} es de {metadata['model_name']!r}, no de {model_cfg.name!r}."
        )
    dtypes: dict[str, int] = {}
    for info in tensors.values():
        dtypes[str(info["dtype"])] = dtypes.get(str(info["dtype"]), 0) + 1
    # Carga estricta en CPU: falla ante nombres o formas que no correspondan al modelo.
    model = CIRYNTransformer(model_cfg)
    model.load_safetensors(model_path, device="cpu")
    del model
    return metadata, dtypes


def _tokenizer_block(tokenizer_dir: Path) -> dict[str, Any]:
    meta = json.loads((tokenizer_dir / "tokenizer_meta.json").read_text(encoding="utf-8"))
    checks = json.loads((tokenizer_dir / "checksums.json").read_text(encoding="utf-8"))
    return {
        "name": str(meta.get("name", "CIRYN-Tok-v1")),
        "version": str(meta.get("version", "")),
        "vocab_size": int(meta.get("vocab_size", 0)) or None,
        "tokenizer_json_sha256": str(checks.get("tokenizer.json", "")),
    }


def _experiment_blocks(
    experiment_dir: Path,
    *,
    checkpoint_meta: dict[str, str],
    allow_dirty: bool,
) -> dict[str, Any]:
    summary: dict[str, Any] = json.loads(
        (experiment_dir / "summary.json").read_text(encoding="utf-8")
    )
    metadata: dict[str, Any] = json.loads(
        (experiment_dir / "metadata.json").read_text(encoding="utf-8")
    )
    exp_id = str(summary.get("experiment_id", ""))
    ckpt_exp = checkpoint_meta.get("experiment_id")
    if ckpt_exp is not None and ckpt_exp != exp_id:
        raise ValueError(f"El checkpoint es de {ckpt_exp!r} y el resumen de {exp_id!r}.")
    if metadata.get("git_dirty") and not allow_dirty:
        raise ValueError(
            f"{exp_id} se entrenó con git_dirty=true; un release necesita un commit limpio."
        )
    train_seconds = float(summary.get("cumulative_train_seconds", 0.0))
    return {
        "experiment_id": exp_id,
        "git_commit": summary.get("git_commit") or metadata.get("git_commit"),
        "git_dirty": bool(metadata.get("git_dirty", False)),
        "final_step": summary.get("global_step"),
        "tokens_trained": summary.get("tokens_seen"),
        "validation_metrics_final": summary.get("last_eval"),
        "training_summary": {
            "device": summary.get("device"),
            "dtype": summary.get("dtype"),
            "world_size": summary.get("world_size"),
            "cumulative_train_seconds": round(train_seconds, 2),
            "cumulative_train_hours": round(train_seconds / 3600.0, 2),
            "avg_tokens_per_sec": summary.get("avg_tokens_per_sec"),
            "skipped_steps": summary.get("skipped_steps"),
            "last_train_loss": summary.get("last_train_loss"),
        },
    }


def export_release(
    checkpoint_dir: Path,
    releases_root: Path,
    release_name: str,
    *,
    tokenizer_dir: Path,
    experiment_dir: Path | None = None,
    dataset: dict[str, Any] | None = None,
    allow_dirty: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Crea `releases_root/release_name/` desde `checkpoint_dir` y devuelve `(ruta, manifiesto)`.

    Verifica el SHA-256 del checkpoint, que sus pesos correspondan exactamente al modelo de
    `config_resolved.json` y, si se da `experiment_dir`, que el resumen sea del mismo
    experimento y con `git_dirty == false`.
    """
    name = parse_release_name(release_name)
    checkpoint_dir = checkpoint_dir.resolve()
    releases_root = releases_root.resolve()
    target = releases_root / name.full
    if target.exists():
        raise FileExistsError(f"El release ya existe y no se sobrescribe: {target}")

    source_checks = verify_checkpoint_integrity(checkpoint_dir)
    src_model = checkpoint_dir / "model.safetensors"
    src_config = checkpoint_dir / "config_resolved.json"
    config: dict[str, Any] = json.loads(src_config.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.model_validate(config["model"])
    ckpt_meta, dtypes = _check_weights_only(src_model, model_cfg)

    manifest: dict[str, Any] = {
        "release_version": name.full,
        "stage": name.stage,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "model_name": model_cfg.name,
        "parameters": model_cfg.expected_parameters(),
        "max_seq_len": model_cfg.max_seq_len,
        "weights_dtype": ",".join(sorted(dtypes)),
        "tokenizer": _tokenizer_block(tokenizer_dir),
    }
    if experiment_dir is not None:
        manifest.update(
            _experiment_blocks(experiment_dir, checkpoint_meta=ckpt_meta, allow_dirty=allow_dirty)
        )
    if dataset is not None:
        manifest["dataset"] = dataset
    manifest["parent_checkpoint"] = {
        "experiment_id": ckpt_meta.get("experiment_id"),
        "checkpoint": checkpoint_dir.name,
        "global_step": int(ckpt_meta["global_step"]) if "global_step" in ckpt_meta else None,
        "tokens_seen": int(ckpt_meta["tokens_seen"]) if "tokens_seen" in ckpt_meta else None,
        "checksums": dict(sorted(source_checks.items())),
    }
    manifest["exact_tensor_parity_with_parent"] = True

    releases_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = releases_root / f".{name.full}.tmp.{os.getpid()}.{uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=False, exist_ok=False)
    try:
        rel_model = tmp_dir / "model.safetensors"
        shutil.copyfile(src_model, rel_model)
        model_sha = compute_file_sha256(rel_model)
        if model_sha != source_checks["model.safetensors"]:
            raise ValueError("La copia de model.safetensors no coincide con el checkpoint.")
        rel_config = tmp_dir / "config_resolved.json"
        shutil.copyfile(src_config, rel_config)
        config_sha = compute_file_sha256(rel_config)

        manifest["artifacts"] = {
            "model_safetensors_bytes": rel_model.stat().st_size,
            "model_safetensors_sha256": model_sha,
            "config_resolved_sha256": config_sha,
        }
        rel_manifest = tmp_dir / "manifest.json"
        _write_json_lf(rel_manifest, manifest)
        _write_json_lf(
            tmp_dir / "checksums.json",
            {
                "model.safetensors": model_sha,
                "config_resolved.json": config_sha,
                "manifest.json": compute_file_sha256(rel_manifest),
            },
            sort_keys=True,
        )
        os.replace(tmp_dir, target)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target, manifest


@torch.no_grad()
def verify_release(
    release_dir: Path,
    tokenizer_dir: Path,
    *,
    device: str = "cpu",
    prompts: Sequence[str] = DEFAULT_VERIFY_PROMPTS,
    greedy_tokens: int = 16,
    num_threads: int = 4,
) -> dict[str, Any]:
    """Carga el release (SHA-256 incluido) en `device` y comprueba que no produce `NaN`.

    Por cada prompt hace una pasada hacia adelante, calcula la pérdida sobre el propio prompt
    y genera `greedy_tokens` tokens en greedy, solo como muestra de que el modelo responde.
    """
    from ciryn.inference.loader import load_inference_bundle  # evita importación circular

    model, tokenizer, info = load_inference_bundle(
        release_dir, tokenizer_dir, verify_checksums=True, num_threads=num_threads, device=device
    )
    target = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    all_finite = True
    t0 = time.perf_counter()
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=target)
        logits = model(x).logits
        finite = bool(torch.isfinite(logits).all().item())
        loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:]).item() if len(ids) > 1 else None
        generated = list(ids)
        for _ in range(greedy_tokens):
            window = torch.tensor(
                [generated[-model.config.max_seq_len :]], dtype=torch.long, device=target
            )
            step_logits = model(window).logits[0, -1]
            finite &= bool(torch.isfinite(step_logits).all().item())
            generated.append(int(step_logits.argmax().item()))
        all_finite &= finite and (loss is None or math.isfinite(loss))
        results.append(
            {
                "prompt": prompt,
                "prompt_tokens": len(ids),
                "logits_shape": list(logits.shape),
                "logits_finite": finite,
                "prompt_loss": round(loss, 6) if loss is not None else None,
                "greedy_continuation": tokenizer.decode(generated[len(ids) :]),
            }
        )
    return {
        "release_dir": str(Path(release_dir).resolve()),
        "release_version": info.release_version,
        "stage": info.stage,
        "model_name": info.model_name,
        "parameters": info.parameters,
        "model_sha256": info.model_sha256,
        "device": info.device,
        "dtype": info.dtype,
        "load_seconds": info.load_seconds,
        "forward_seconds": round(time.perf_counter() - t0, 3),
        "all_finite": all_finite,
        "torch_version": torch.__version__,
        "prompts": results,
    }
