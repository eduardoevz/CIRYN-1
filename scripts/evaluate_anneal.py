"""Evaluación comparativa estricta v0.5.0-alpha vs v0.7.0-anneal (EXP-13-ANNEAL-EVAL-001)."""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ciryn.config import load_project_config
from ciryn.evaluation import (
    compute_bilingual_gap,
    evaluate_memmap_perplexity,
    evaluate_prompt_suite,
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
from ciryn.utils.integrity import verify_file_sha256

DRIVE_PRETRAIN_PARENT_ID = "1WKevenCkflVnJskAsnFTiIFTGg639Avs"


def _verify_dir_checksums(target_dir: Path) -> dict[str, str]:
    checksum_path = target_dir / "checksums.json"
    if not checksum_path.exists():
        raise FileNotFoundError(f"Falta checksums.json en {target_dir}")
    expected: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
    for filename, expected_hash in expected.items():
        fpath = target_dir / filename
        if not fpath.exists():
            raise FileNotFoundError(f"Archivo listado en checksums.json ausente: {fpath}")
        if not verify_file_sha256(fpath, expected_hash):
            raise ValueError(
                f"Corrupción detectada en {target_dir.name}/{filename}: "
                f"esperado {expected_hash}, obtenido {compute_file_sha256(fpath)}."
            )
    return expected


def _export_anneal_release(
    *,
    ckpt_dir: Path,
    release_dir: Path,
    model_cfg: Any,
    alpha_sha256: str,
    anneal_experiment_id: str,
) -> dict[str, Any]:
    """Exporta `best/` (o paso final) a release inmutable `CIRYN-1-small-v0.7.0-anneal`."""
    hashes = _verify_dir_checksums(ckpt_dir)
    src_model_sha = hashes["model.safetensors"]
    model = CIRYNTransformer(model_cfg)
    model.load_safetensors(
        ckpt_dir / "model.safetensors",
        device="cpu",
        expected_sha256=src_model_sha,
    )
    model.eval()

    release_dir.mkdir(parents=True, exist_ok=True)
    out_model = release_dir / "model.safetensors"
    new_sha = model.save_safetensors(
        out_model,
        extra_metadata={
            "release_version": "CIRYN-1-small-v0.7.0-anneal",
            "stage": "anneal",
            "init_from": "CIRYN-1-small-v0.5.0-alpha",
            "experiment_id": anneal_experiment_id,
        },
    )

    # Verificar paridad exacta tensor por tensor contra el checkpoint fuente
    check_model = CIRYNTransformer(model_cfg)
    check_model.load_safetensors(out_model, device="cpu", expected_sha256=new_sha)
    for (k1, v1), (k2, v2) in zip(
        model.state_dict().items(), check_model.state_dict().items(), strict=True
    ):
        assert k1 == k2 and torch.equal(v1, v2), f"Desajuste tensorial en {k1}"

    cfg_src = ckpt_dir / "config_resolved.json"
    cfg_dst = release_dir / "config_resolved.json"
    if cfg_src.exists():
        shutil.copyfile(cfg_src, cfg_dst)
    else:
        cfg_dst.write_text(
            json.dumps({"model": model_cfg.model_dump(mode="json")}, indent=2),
            encoding="utf-8",
        )

    manifest = {
        "release_version": "CIRYN-1-small-v0.7.0-anneal",
        "stage": "anneal",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_checkpoint": ckpt_dir.name,
        "source_checkpoint_sha256": src_model_sha,
        "init_release": "CIRYN-1-small-v0.5.0-alpha",
        "init_release_sha256": alpha_sha256,
        "experiment_id": anneal_experiment_id,
        "model_name": model_cfg.name,
        "parameters": model_cfg.expected_parameters(),
        "model_safetensors_bytes": out_model.stat().st_size,
        "model_safetensors_sha256": new_sha,
    }
    manifest_dst = release_dir / "manifest.json"
    manifest_dst.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    checksums = {
        "model.safetensors": new_sha,
        "config_resolved.json": compute_file_sha256(cfg_dst),
        "manifest.json": compute_file_sha256(manifest_dst),
    }
    (release_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _run_gdrive(args: list[str], *, retries: int = 4) -> str:
    gdrive = shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"
    for attempt in range(1, retries + 1):
        proc = subprocess.run([gdrive, *args], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            time.sleep(1.8)
            return proc.stdout.strip()
        err = (proc.stderr or proc.stdout).strip()
        if "rateLimitExceeded" in err or "403" in err or "429" in err:
            time.sleep(15 * attempt)
            continue
        raise RuntimeError(f"gdrive falló: {err}")
    raise RuntimeError("gdrive agotó reintentos por rate limit.")


def _backup_release_to_drive(
    release_dir: Path,
    eval_summary_path: Path,
    *,
    parent_id: str,
) -> dict[str, Any]:
    out = _run_gdrive(["mutate", "mkdir", "EXP-13-ANNEAL-SMALL-001", "--parent", parent_id])
    match = re.search(r"ID:\s*([A-Za-z0-9_-]+)", out)
    if not match:
        raise RuntimeError(f"No se pudo parsear ID de carpeta Drive: {out}")
    folder_id = match.group(1)

    uploaded: list[dict[str, str]] = []
    model_drive_id = ""
    for fpath in (
        release_dir / "model.safetensors",
        release_dir / "config_resolved.json",
        release_dir / "manifest.json",
        release_dir / "checksums.json",
        eval_summary_path,
    ):
        up_out = _run_gdrive(["mutate", "upload", str(fpath), "--parent", folder_id])
        fid_m = re.search(r"ID:\s*([A-Za-z0-9_-]+)", up_out)
        fid = fid_m.group(1) if fid_m else "unknown"
        uploaded.append({"name": fpath.name, "id": fid})
        if fpath.name == "model.safetensors":
            model_drive_id = fid

    # Verificación física descargando de vuelta model.safetensors
    local_sha = compute_file_sha256(release_dir / "model.safetensors")
    with tempfile.TemporaryDirectory() as tmpd:
        dl_path = Path(tmpd) / "model.safetensors"
        _run_gdrive(["readonly", "download", model_drive_id, "--out", str(dl_path)])
        dl_sha = compute_file_sha256(dl_path)

    return {
        "parent_folder_id": parent_id,
        "anneal_folder_id": folder_id,
        "files": uploaded,
        "model_drive_id": model_drive_id,
        "local_sha256": local_sha,
        "downloaded_sha256": dl_sha,
        "physical_download_sha256_verified": local_sha == dl_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluación comparativa v0.5.0-alpha vs v0.7.0-anneal (Fase 13)."
    )
    parser.add_argument("--experiment-id", type=str, default="EXP-13-ANNEAL-EVAL-001")
    parser.add_argument("--anneal-exp-id", type=str, default="EXP-13-ANNEAL-SMALL-001")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval/base_eval.yaml"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backup-drive", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config, repo / args.eval_config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None and cfg.evaluation is not None
    eval_cfg = cfg.evaluation

    configure_cpu_threads(args.threads)
    set_global_seed(args.seed)
    logger = configure_logging(
        name="ciryn.evaluate_anneal",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    alpha_dir = cfg.paths.checkpoint_dir / "releases" / "CIRYN-1-small-v0.5.0-alpha"
    alpha_hashes = _verify_dir_checksums(alpha_dir)
    alpha_sha = alpha_hashes["model.safetensors"]
    logger.info("Release Alpha base intacto verificado: SHA-256=%s", alpha_sha)

    anneal_ckpt_root = cfg.paths.checkpoint_dir / args.anneal_exp_id
    best_ckpt = anneal_ckpt_root / "best"
    if not best_ckpt.is_dir():
        latest_txt = anneal_ckpt_root / "latest_checkpoint.txt"
        if not latest_txt.exists():
            raise FileNotFoundError(
                f"No se encontró checkpoint best/ ni latest en {anneal_ckpt_root}"
            )
        best_ckpt = anneal_ckpt_root / latest_txt.read_text(encoding="utf-8").strip()

    anneal_release_dir = cfg.paths.checkpoint_dir / "releases" / "CIRYN-1-small-v0.7.0-anneal"
    release_manifest = _export_anneal_release(
        ckpt_dir=best_ckpt,
        release_dir=anneal_release_dir,
        model_cfg=cfg.model,
        alpha_sha256=alpha_sha,
        anneal_experiment_id=args.anneal_exp_id,
    )
    logger.info(
        "Release exportado %s desde %s (SHA-256=%s)",
        anneal_release_dir.name,
        best_ckpt.name,
        release_manifest["model_safetensors_sha256"],
    )

    tokenized_dir = (repo / eval_cfg.tokenized_dir).resolve()
    tokenizer = CIRYNTokenizer.from_dir(
        (repo / eval_cfg.tokenizer_dir).resolve(), verify_checksum=True
    )

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))

    results: dict[str, dict[str, Any]] = {}
    with ExitStack() as stack:
        test_es_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_es.bin", seq_len=eval_cfg.seq_len)
        )
        test_en_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_en.bin", seq_len=eval_cfg.seq_len)
        )

        for label, rdir in (
            ("v0.5.0-alpha", alpha_dir),
            ("v0.7.0-anneal", anneal_release_dir),
        ):
            rhashes = _verify_dir_checksums(rdir)
            rsha = rhashes["model.safetensors"]
            model = CIRYNTransformer(cfg.model)
            model.load_safetensors(rdir / "model.safetensors", device="cpu", expected_sha256=rsha)
            model.eval()

            logger.info("Evaluando %s sobre 512 bloques de test_es y test_en...", label)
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

            samples = evaluate_prompt_suite(
                model,
                tokenizer,
                prompts_es=eval_cfg.prompts_es,
                prompts_en=eval_cfg.prompts_en,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=0.45,
                top_k=20,
                top_p=0.85,
                repetition_penalty=1.15,
                seed=args.seed,
            )

            results[label] = {
                "model_sha256": rsha,
                "test_es": es_res.to_dict(),
                "test_en": en_res.to_dict(),
                "bilingual_gap": gap,
                "generation_aggregates": {
                    "greedy": samples["greedy"]["aggregates"]["overall"],
                    "controlled_sampling": samples["controlled_sampling"]["aggregates"]["overall"],
                },
            }
            (tracker.exp_dir / f"samples_20_{label}.json").write_text(
                json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            logger.info(
                "-> %s | test_es=%.4f (PPL %.2f) | test_en=%.4f (PPL %.2f) | mean_ppl=%.2f",
                label,
                es_res.loss,
                es_res.ppl,
                en_res.loss,
                en_res.ppl,
                gap["mean_ppl"],
            )
            del model
            gc.collect()

    a_es = float(results["v0.5.0-alpha"]["test_es"]["ppl"])
    a_en = float(results["v0.5.0-alpha"]["test_en"]["ppl"])
    n_es = float(results["v0.7.0-anneal"]["test_es"]["ppl"])
    n_en = float(results["v0.7.0-anneal"]["test_en"]["ppl"])

    improved_es = n_es < a_es
    improved_en = n_en < a_en
    promote = improved_es and improved_en

    # Re-verificar que v0.5.0-alpha no sufrió alteración alguna
    alpha_after_sha = compute_file_sha256(alpha_dir / "model.safetensors")

    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "release_manifest": release_manifest,
        "alpha_intact_verified": alpha_after_sha == alpha_sha,
        "comparison": results,
        "delta_vs_alpha": {
            "test_es_ppl_delta": round(n_es - a_es, 4),
            "test_en_ppl_delta": round(n_en - a_en, 4),
            "test_es_loss_delta": round(
                float(results["v0.7.0-anneal"]["test_es"]["loss"])
                - float(results["v0.5.0-alpha"]["test_es"]["loss"]),
                6,
            ),
            "test_en_loss_delta": round(
                float(results["v0.7.0-anneal"]["test_en"]["loss"])
                - float(results["v0.5.0-alpha"]["test_en"]["loss"]),
                6,
            ),
            "improved_test_es": improved_es,
            "improved_test_en": improved_en,
        },
        "promotion_gate": {
            "verdict": "PROMOTE_TO_FASE_14" if promote else "KEEP_V0_5_0_ALPHA",
            "recommended_fase14_base": (
                "checkpoints/releases/CIRYN-1-small-v0.7.0-anneal"
                if promote
                else "checkpoints/releases/CIRYN-1-small-v0.5.0-alpha"
            ),
        },
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }
    tracker.write_summary(summary)

    if args.backup_drive:
        logger.info("Respaldando v0.7.0-anneal en Google Drive con verificación física SHA-256...")
        drive_info = _backup_release_to_drive(
            anneal_release_dir,
            tracker.exp_dir / "summary.json",
            parent_id=DRIVE_PRETRAIN_PARENT_ID,
        )
        summary["drive_backup"] = drive_info
        tracker.write_summary(summary)
        (tracker.exp_dir / "drive_backup_anneal_manifest.json").write_text(
            json.dumps(drive_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
