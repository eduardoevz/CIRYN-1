"""Fusión convexa reproducible (Model Soup) de checkpoints SFT v2 en la misma trayectoria."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ciryn.config import load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.training import compute_file_sha256
from ciryn.utils.integrity import verify_file_sha256


def _verify_dir_checksums(target_dir: Path) -> dict[str, str]:
    checksum_path = target_dir / "checksums.json"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Falta checksums.json en {target_dir}")
    expected: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
    for fname, exp_sha in expected.items():
        fpath = target_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Archivo ausente en {target_dir}: {fname}")
        if not verify_file_sha256(fpath, exp_sha):
            raise ValueError(f"Corrupción SHA-256 en {target_dir.name}/{fname}")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exporta release Model Soup convexo (1-alpha)*A + alpha*B (Fase 14)."
    )
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument(
        "--parent-a",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.8.1-sft2"),
    )
    parser.add_argument(
        "--parent-b",
        type=Path,
        default=Path("checkpoints/EXP-14-SFT-V2-003/step_00000402"),
    )
    parser.add_argument("--alpha", type=float, default=0.70)
    parser.add_argument("--release-version", type=str, default="CIRYN-1-small-v0.8.3-sft2")
    args = parser.parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"alpha debe estar en [0, 1], recibido: {args.alpha}")

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None

    dir_a = (repo / args.parent_a).resolve()
    dir_b = (repo / args.parent_b).resolve()
    checks_a = _verify_dir_checksums(dir_a)
    checks_b = _verify_dir_checksums(dir_b)

    sha_a = checks_a["model.safetensors"]
    sha_b = checks_b["model.safetensors"]

    model_a = CIRYNTransformer(cfg.model)
    model_a.load_safetensors(dir_a / "model.safetensors", device="cpu", expected_sha256=sha_a)
    model_b = CIRYNTransformer(cfg.model)
    model_b.load_safetensors(dir_b / "model.safetensors", device="cpu", expected_sha256=sha_b)

    sd_a = model_a.state_dict()
    sd_b = model_b.state_dict()
    merged_sd: dict[str, torch.Tensor] = {
        k: ((1.0 - args.alpha) * sd_a[k] + args.alpha * sd_b[k]).to(sd_a[k].dtype) for k in sd_a
    }

    out_model = CIRYNTransformer(cfg.model)
    out_model.load_state_dict(merged_sd, strict=True)
    if cfg.model.tie_word_embeddings:
        out_model.lm_head.weight = out_model.tok_emb.weight
    out_model.eval()

    rel_dir = (cfg.paths.checkpoint_dir / "releases" / args.release_version).resolve()
    rel_dir.mkdir(parents=True, exist_ok=True)
    rel_weights = rel_dir / "model.safetensors"
    rel_sha = out_model.save_safetensors(
        rel_weights,
        extra_metadata={
            "release_version": args.release_version,
            "stage": "sft2_soup",
            "soup_alpha": f"{args.alpha:.2f}",
            "parent_a": dir_a.name,
            "parent_a_sha256": sha_a,
            "parent_b": f"{dir_b.parent.name}/{dir_b.name}",
            "parent_b_sha256": sha_b,
        },
    )

    # Verificar paridad exacta tensor por tensor al recargar
    check_m = CIRYNTransformer(cfg.model)
    check_m.load_safetensors(rel_weights, device="cpu", expected_sha256=rel_sha)
    for (k1, v1), (k2, v2) in zip(
        out_model.state_dict().items(), check_m.state_dict().items(), strict=True
    ):
        assert k1 == k2 and torch.equal(v1, v2), f"Desajuste tensorial en {k1}"

    rel_cfg = rel_dir / "config_resolved.json"
    shutil.copyfile(dir_b / "config_resolved.json", rel_cfg)

    manifest: dict[str, Any] = {
        "release_version": args.release_version,
        "stage": "sft2_soup",
        "method": "convex_weight_interpolation_same_trajectory",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "alpha": args.alpha,
        "parent_a": {"path": str(args.parent_a), "sha256": sha_a},
        "parent_b": {"path": str(args.parent_b), "sha256": sha_b},
        "model_name": cfg.model.name,
        "parameters": cfg.model.expected_parameters(),
        "artifacts": {
            "model_safetensors_bytes": rel_weights.stat().st_size,
            "model_safetensors_sha256": rel_sha,
            "config_resolved_sha256": compute_file_sha256(rel_cfg),
        },
    }
    rel_manifest = rel_dir / "manifest.json"
    rel_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    checksums = {
        "model.safetensors": rel_sha,
        "config_resolved.json": compute_file_sha256(rel_cfg),
        "manifest.json": compute_file_sha256(rel_manifest),
    }
    (rel_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
