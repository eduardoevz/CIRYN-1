"""Script reproducible de Fase 03: ingesta, limpieza, dedup, PII y empaquetado uint16."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.data import ingest_raw_sources, pack_tokenized_dataset, process_raw_to_clean
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)


def _git_commit_short(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def _write_quality_samples_md(
    samples: dict[str, list[str]],
    out_path: Path,
    experiment_id: str,
) -> None:
    lines = [
        f"# Muestras Aleatorias de Calidad — `{experiment_id}`",
        "",
        "Extractos literales (primeros 500 caracteres) tras limpieza NFC, "
        "filtro de idioma, PII y deduplicación (Contingencia R3.3).",
        "",
    ]
    for src_id, docs in samples.items():
        lines.append(f"## Fuente: `{src_id}` ({len(docs)} muestras)")
        lines.append("")
        for i, doc in enumerate(docs, start=1):
            snippet = doc.replace("\n", " ")[:400]
            lines.append(f"{i}. {snippet}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye dataset_v1 (uint16 mmap) — Fase 03.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/pretrain_v1.yaml"),
        help="Ruta al archivo YAML del pipeline de datos.",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=f"EXP-03-{datetime.now(UTC).strftime('%Y%m%d')}-001",
        help="Identificador único de la ejecución (Regla 9).",
    )
    parser.add_argument(
        "--mini-mb",
        type=float,
        default=None,
        help="Modo piloto: escala el volumen total limpio a N MB en un directorio separado.",
    )
    parser.add_argument(
        "--force-ingest",
        action="store_true",
        help="Re-descarga los shards crudos aunque ya existan verificados por SHA-256.",
    )
    parser.add_argument(
        "--force-process",
        action="store_true",
        help="Re-procesa raw -> processed aunque exista processed_manifest.json verificado.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    logger = configure_logging(name="ciryn.build_dataset")

    cfg_path = args.config if args.config.is_absolute() else repo_root / args.config
    project_cfg = load_project_config(
        repo_root / "configs" / "base.yaml",
        override_paths=(cfg_path,),
        env_file=repo_root / ".env",
        resolve_root=repo_root,
    )
    if project_cfg.data_pipeline is None:
        raise RuntimeError("La configuración cargada no incluye la sección `data_pipeline`.")

    dp_cfg = project_cfg.data_pipeline
    set_global_seed(project_cfg.project.seed)
    configure_cpu_threads(project_cfg.hardware.num_threads)

    total_clean_mb = sum(s.clean_target_mb for s in dp_cfg.sources)
    if args.mini_mb is not None:
        scale_factor = args.mini_mb / total_clean_mb
        suffix = "_mini"
        val_toks_override: int | None = 50_000
        test_toks_override: int | None = 50_000
    else:
        scale_factor = 1.0
        suffix = ""
        val_toks_override = None
        test_toks_override = None

    raw_dir = repo_root / f"{dp_cfg.raw_dir}{suffix}"
    processed_dir = repo_root / f"{dp_cfg.processed_dir}{suffix}"
    tokenized_dir = repo_root / f"{dp_cfg.tokenized_dir}{suffix}"
    tok_dir = (
        dp_cfg.tokenizer_dir
        if dp_cfg.tokenizer_dir.is_absolute()
        else repo_root / dp_cfg.tokenizer_dir
    )

    exp_dir = project_cfg.paths.experiments_dir / args.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()

    # 1. Ingesta cruda reanudable (inmutable)
    t0 = time.perf_counter()
    raw_manifest = ingest_raw_sources(
        dp_cfg,
        raw_dir,
        scale_factor=scale_factor,
        reuse_existing=not args.force_ingest,
    )
    ingest_s = round(time.perf_counter() - t0, 2)

    # 2. Limpieza, idioma, PII y deduplicación (exacta + MinHash LSH por idioma)
    t1 = time.perf_counter()
    processed_manifest, quality_samples = process_raw_to_clean(
        dp_cfg,
        raw_dir,
        processed_dir,
        scale_factor=scale_factor,
        reuse_existing=not (args.force_ingest or args.force_process),
    )
    process_s = round(time.perf_counter() - t1, 2)

    # 3. Splits, descontaminación 13-gramas, shuffle y empaquetado uint16
    t2 = time.perf_counter()
    tokenizer = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
    tokenized_meta = pack_tokenized_dataset(
        dp_cfg,
        processed_dir,
        tokenized_dir,
        tokenizer,
        seed=project_cfg.project.seed,
        val_tokens_per_lang=val_toks_override,
        test_tokens_per_lang=test_toks_override,
    )
    pack_s = round(time.perf_counter() - t2, 2)
    total_s = round(time.perf_counter() - t_total, 2)

    snap = collect_hardware_snapshot()
    disk_mb = {
        "raw_mb": _dir_size_mb(raw_dir),
        "processed_mb": _dir_size_mb(processed_dir),
        "tokenized_mb": _dir_size_mb(tokenized_dir),
        "total_dataset_mb": round(
            _dir_size_mb(raw_dir) + _dir_size_mb(processed_dir) + _dir_size_mb(tokenized_dir),
            3,
        ),
    }

    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_short(repo_root),
        "seed": project_cfg.project.seed,
        "mini_mode": args.mini_mb is not None,
        "scale_factor": round(scale_factor, 6),
        "timings_seconds": {
            "ingest": ingest_s,
            "process": process_s,
            "pack_uint16": pack_s,
            "total": total_s,
        },
        "disk_usage_mb": disk_mb,
        "raw_summary": raw_manifest["summary"],
        "processed_summary": processed_manifest["summary"],
        "tokenized_summary": {
            "total_tokens_all_splits": tokenized_meta["total_tokens_all_splits"],
            "anti_contamination": tokenized_meta["anti_contamination"],
            "splits": {
                name: {k: v for k, v in info.items() if k != "decode_preview"}
                for name, info in tokenized_meta["splits"].items()
            },
        },
        "hardware_snapshot": snap.to_dict(),
    }

    (exp_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (exp_dir / "raw_manifest.json").write_text(
        json.dumps(raw_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (exp_dir / "processed_manifest.json").write_text(
        json.dumps(processed_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (exp_dir / "meta.json").write_text(
        json.dumps(tokenized_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_quality_samples_md(
        quality_samples,
        exp_dir / "quality_samples.md",
        args.experiment_id,
    )

    logger.info(
        "Dataset %s listo en %.1fs | total=%d tokens | train=%d (%.1f%% ES / %.1f%% EN) | "
        "disco=%.1f MB | RSS=%.1f MB",
        args.experiment_id,
        total_s,
        tokenized_meta["total_tokens_all_splits"],
        tokenized_meta["splits"]["train"]["tokens"],
        tokenized_meta["splits"]["train"]["es_token_share_pct"],
        tokenized_meta["splits"]["train"]["en_token_share_pct"],
        disk_mb["total_dataset_mb"],
        snap.process_rss_mb,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
