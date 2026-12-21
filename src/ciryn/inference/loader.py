"""Cargador seguro zero-pickle (`.safetensors` + SHA-256) para inferencia local CIRYN-1."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ciryn.config.schema import ModelConfig
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer
from ciryn.utils.hardware import configure_cpu_threads
from ciryn.utils.integrity import verify_file_sha256


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class LoadedReleaseInfo:
    """Metadatos inmutables y verificados del release cargado en inferencia."""

    release_version: str
    stage: str
    model_name: str
    parameters: int
    max_seq_len: int
    vocab_size: int
    model_sha256: str
    model_size_bytes: int
    tokenizer_version: str
    tokenizer_sha256: str
    release_dir: str
    load_seconds: float
    device: str
    dtype: str
    num_threads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_model_config(release_dir: Path, model_cfg: ModelConfig | None) -> ModelConfig:
    if model_cfg is not None:
        return model_cfg
    cfg_path = release_dir / "config_resolved.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"No se proporcionó ModelConfig y falta config_resolved.json en {release_dir}"
        )
    raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_block = raw.get("model")
    if not isinstance(model_block, dict):
        raise ValueError(f"Bloque 'model' inválido o ausente en {cfg_path}")
    return ModelConfig.model_validate(model_block)


def load_inference_bundle(
    release_dir: Path,
    tokenizer_dir: Path,
    *,
    model_cfg: ModelConfig | None = None,
    verify_checksums: bool = True,
    num_threads: int = 4,
    device: str = "cpu",
) -> tuple[CIRYNTransformer, CIRYNTokenizer, LoadedReleaseInfo]:
    """Carga exclusivamente `.safetensors` + `CIRYN-Tok-v1` validando SHA-256, en FP32.

    `device` es `"cpu"` por defecto; `"cuda"` usa la GPU si está disponible.
    """
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Se pidió device={device!r}, pero no hay GPU con CUDA disponible.")
    t0 = time.perf_counter()
    active_threads = configure_cpu_threads(num_threads)

    rel = release_dir.resolve()
    model_path = rel / "model.safetensors"
    if not model_path.exists():
        raise FileNotFoundError(f"Archivo de pesos .safetensors no encontrado: {model_path}")

    expected_model_sha: str | None = None
    checksum_path = rel / "checksums.json"
    if verify_checksums:
        if not checksum_path.exists():
            raise FileNotFoundError(f"Falta checksums.json obligatorio en {rel}")
        checks: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
        for fname, exp_hash in checks.items():
            fpath = rel / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Archivo listado en checksums ausente: {fpath}")
            if not verify_file_sha256(fpath, exp_hash):  # tolera LF/CRLF en texto (ADR-010)
                raise ValueError(
                    f"Corrupción SHA-256 detectada en {fname}: "
                    f"esperado {exp_hash}, obtenido {_sha256_file(fpath)}."
                )
        expected_model_sha = checks.get("model.safetensors")

    resolved_model_cfg = _resolve_model_config(rel, model_cfg)
    tokenizer = CIRYNTokenizer.from_dir(
        tokenizer_dir.resolve(), verify_checksum=verify_checksums
    )
    if tokenizer.vocab_size != resolved_model_cfg.vocab_size:
        raise ValueError(
            f"Vocabulario incompatible: modelo={resolved_model_cfg.vocab_size}, "
            f"tokenizador={tokenizer.vocab_size}."
        )

    model = CIRYNTransformer(resolved_model_cfg)
    model.load_safetensors(
        model_path,
        device="cpu",
        expected_sha256=expected_model_sha,
    )
    actual_sha = expected_model_sha or _sha256_file(model_path)
    model.to(target)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    manifest_path = rel / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    tok_checks_path = tokenizer_dir.resolve() / "checksums.json"
    tok_checks: dict[str, str] = (
        json.loads(tok_checks_path.read_text(encoding="utf-8"))
        if tok_checks_path.exists()
        else {}
    )

    load_sec = time.perf_counter() - t0
    info = LoadedReleaseInfo(
        release_version=str(manifest.get("release_version", rel.name)),
        stage=str(manifest.get("stage", "unknown")),
        model_name=resolved_model_cfg.name,
        parameters=resolved_model_cfg.expected_parameters(),
        max_seq_len=resolved_model_cfg.max_seq_len,
        vocab_size=resolved_model_cfg.vocab_size,
        model_sha256=actual_sha,
        model_size_bytes=model_path.stat().st_size,
        tokenizer_version=str(tokenizer.metadata.get("version", "CIRYN-Tok-v1")),
        tokenizer_sha256=str(tok_checks.get("tokenizer.json", "")),
        release_dir=str(rel),
        load_seconds=round(load_sec, 4),
        device=str(target),
        dtype="float32",
        num_threads=active_threads,
    )
    return model, tokenizer, info
