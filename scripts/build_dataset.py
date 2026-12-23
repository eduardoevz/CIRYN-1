"""Script reproducible de Fase 03: ingesta, limpieza, dedup, PII y empaquetado uint16."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ciryn.config import DataPipelineConfig, load_project_config
from ciryn.data import ingest_raw_sources, pack_tokenized_dataset, process_raw_to_clean
from ciryn.data.ingest import purge_expired_raw_shards
from ciryn.evaluation import compute_file_sha256, extract_blind_eval_texts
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


def _texts_from_bin(path: Path, tokenizer: CIRYNTokenizer) -> list[str]:
    """Decodifica un `.bin` uint16 (p. ej. `test_es.bin` de v1) en un texto por documento."""
    tokens = np.fromfile(path, dtype=np.uint16)
    ends = np.flatnonzero(tokens == tokenizer.eos_id)
    starts = np.concatenate(([0], ends + 1))
    stops = np.concatenate((ends, [len(tokens)]))
    texts = (
        tokenizer.decode(tokens[a:b].tolist(), skip_special_tokens=True)
        for a, b in zip(starts, stops, strict=True)
        if b > a
    )
    return [t for t in texts if t.strip()]


def _texts_from_jsonl(path: Path) -> list[str]:
    opener = gzip.open if path.name.endswith(".gz") else open
    texts: list[str] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text") if isinstance(row, dict) else row
            if not isinstance(text, str):
                raise ValueError(
                    f"{path.name}:{line_no}: cada línea debe ser un texto o un objeto con `text`"
                )
            texts.append(text)
    return texts


def load_extra_eval_texts(paths: list[Path], tokenizer: CIRYNTokenizer) -> list[str]:
    """Carga textos de evaluación externos para descontaminar `train`.

    Formatos: `.yaml`/`.yml`/`.json` (suite ciega con `items`), `.txt` (un texto por línea),
    `.jsonl`/`.jsonl.gz` (texto o `{"text": ...}` por línea) y `.bin` uint16 (un texto por
    documento, separado por EOS). Nunca registra ni imprime el contenido.
    """
    texts: list[str] = []
    for path in paths:
        name = path.name.lower()
        if not path.is_file():
            raise FileNotFoundError(f"--extra-eval-file no existe: {path.name}")
        if name.endswith((".yaml", ".yml", ".json")):
            suite = yaml.safe_load(path.read_text(encoding="utf-8"))
            loaded = extract_blind_eval_texts(suite)
        elif name.endswith(".txt"):
            loaded = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        elif name.endswith((".jsonl", ".jsonl.gz")):
            loaded = _texts_from_jsonl(path)
        elif name.endswith(".bin"):
            loaded = _texts_from_bin(path, tokenizer)
        else:
            raise ValueError(f"Formato no soportado en --extra-eval-file: {path.name}")
        loaded = [t for t in loaded if t.strip()]
        if not loaded:
            raise ValueError(f"--extra-eval-file no aporta ningún texto: {path.name}")
        texts.extend(loaded)
    return texts


def missing_decontam_inputs(
    dp_cfg: DataPipelineConfig, extra_eval_files: list[Path], repo_root: Path
) -> list[str]:
    """Archivos de evaluación que la config exige descontaminar y no se han pasado.

    Se comparan por SHA-256 y no por nombre: `test_es.bin` existe en `v1` y en `v2`.
    """
    given = {compute_file_sha256(path) for path in extra_eval_files}
    missing = [
        name for name, sha in dp_cfg.required_eval_sha256.items() if sha.lower() not in given
    ]
    if dp_cfg.blind_eval_seal is not None:
        seal_path = repo_root / dp_cfg.blind_eval_seal
        if not seal_path.is_file():
            missing.append(f"suite ciega (falta su sello {dp_cfg.blind_eval_seal.as_posix()})")
        else:
            seal = yaml.safe_load(seal_path.read_text(encoding="utf-8"))
            sealed_sha = seal.get("sha256") if isinstance(seal, dict) else None
            if str(sealed_sha).lower() not in given:
                missing.append("suite ciega (ningún archivo coincide con su sello)")
    return missing


def check_lang_balance(
    es_token_share_pct: float, target_es_pct: float, tolerance_pct: float
) -> dict[str, Any]:
    """Compara la proporción real de tokens ES en `train` con el objetivo ± tolerancia."""
    deviation = abs(es_token_share_pct - target_es_pct)
    return {
        "target_es_pct": target_es_pct,
        "tolerance_pct": tolerance_pct,
        "es_token_share_pct": es_token_share_pct,
        "deviation_pct": round(deviation, 4),
        "within_tolerance": deviation <= tolerance_pct,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construye dataset_v1/v2 (uint16 mmap).")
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
    parser.add_argument(
        "--require-revision",
        action="store_true",
        help="Exige que toda fuente fije `revision` de Hugging Face antes de descargar.",
    )
    parser.add_argument(
        "--extra-eval-file",
        type=Path,
        action="append",
        default=[],
        help="Texto de evaluación extra para descontaminar train (.yaml/.json de suite ciega, "
        ".txt, .jsonl, .jsonl.gz o .bin uint16). Se puede repetir.",
    )
    parser.add_argument(
        "--extra-eval-ngram-size",
        type=int,
        default=None,
        help="Tamaño de n-grama (>= 5) solo para textos no-`.bin` de --extra-eval-file "
        "(p. ej. la suite ciega); los `.bin` usan siempre `decontam_ngram_size` (13).",
    )
    parser.add_argument(
        "--extra-eval-bin-stride",
        type=int,
        default=1,
        help="Paso entre n-gramas indexados solo para los `.bin` de --extra-eval-file "
        "(p. ej. 6); acota la RAM. Los demás formatos usan siempre 1.",
    )
    parser.add_argument(
        "--allow-missing-decontam",
        action="store_true",
        help="Solo para pilotos: construye aunque falten archivos de evaluación que la "
        "config exige descontaminar. Queda registrado en summary.json.",
    )
    parser.add_argument(
        "--purge-expired-raw",
        action="store_true",
        help="Al terminar, borra los shards crudos si venció `raw_retention_days`.",
    )
    parser.add_argument("--target-es-pct", type=float, default=55.0)
    parser.add_argument("--lang-tolerance-pct", type=float, default=3.0)
    parser.add_argument(
        "--strict-lang-balance",
        action="store_true",
        help="Termina con código 1 si el %% de tokens ES de train sale de la tolerancia.",
    )
    args = parser.parse_args(argv)
    if args.extra_eval_ngram_size is not None and not args.extra_eval_file:
        parser.error("--extra-eval-ngram-size requiere al menos un --extra-eval-file")
    if args.extra_eval_bin_stride < 1:
        parser.error("--extra-eval-bin-stride debe ser >= 1")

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

    # 0. Comprobar tokenizador y textos de evaluación antes de descargar o crear nada
    tokenizer = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
    extra_eval_texts: list[str] | None = None
    extra_eval_strides: list[int] = []
    extra_eval_ngram_sizes: list[int] = []
    has_bin_extra = False
    if args.extra_eval_file:
        extra_eval_texts = []
        base_n = dp_cfg.dedup.decontam_ngram_size
        non_bin_n = args.extra_eval_ngram_size if args.extra_eval_ngram_size is not None else base_n
        for path in args.extra_eval_file:
            loaded = load_extra_eval_texts([path], tokenizer)
            is_bin = path.name.lower().endswith(".bin")
            has_bin_extra = has_bin_extra or is_bin
            stride = args.extra_eval_bin_stride if is_bin else 1
            ngram_size = base_n if is_bin else non_bin_n
            extra_eval_texts.extend(loaded)
            extra_eval_strides.extend([stride] * len(loaded))
            extra_eval_ngram_sizes.extend([ngram_size] * len(loaded))
    pack_extra_ngram_size: int | list[int] | None = (
        None
        if args.extra_eval_ngram_size is None
        else (extra_eval_ngram_sizes if has_bin_extra else args.extra_eval_ngram_size)
    )
    missing_decontam = missing_decontam_inputs(dp_cfg, args.extra_eval_file, repo_root)
    if missing_decontam:
        detail = (
            f"dataset {dp_cfg.version}: faltan en --extra-eval-file: "
            + ", ".join(missing_decontam)
        )
        if not args.allow_missing_decontam:
            raise ValueError(f"{detail}. Para un piloto, usa --allow-missing-decontam.")
        logger.warning("%s. Se continúa por --allow-missing-decontam.", detail)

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
        require_revision=args.require_revision or dp_cfg.require_revision,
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
    tokenized_meta = pack_tokenized_dataset(
        dp_cfg,
        processed_dir,
        tokenized_dir,
        tokenizer,
        seed=project_cfg.project.seed,
        val_tokens_per_lang=val_toks_override,
        test_tokens_per_lang=test_toks_override,
        extra_eval_texts=extra_eval_texts,
        extra_eval_ngram_size=pack_extra_ngram_size,
        extra_eval_stride=extra_eval_strides,
    )
    pack_s = round(time.perf_counter() - t2, 2)

    # 4. Balance real ES/EN de train y retención de la Capa 1 (crudos)
    lang_check = check_lang_balance(
        float(tokenized_meta["splits"]["train"]["es_token_share_pct"]),
        args.target_es_pct,
        args.lang_tolerance_pct,
    )
    if not lang_check["within_tolerance"]:
        logger.warning(
            "Balance ES/EN fuera de rango: %.2f%% ES (objetivo %.1f%% ± %.1f)",
            lang_check["es_token_share_pct"],
            args.target_es_pct,
            args.lang_tolerance_pct,
        )
    raw_purge: dict[str, Any] | None = None
    if args.purge_expired_raw:
        raw_purge = purge_expired_raw_shards(raw_dir, dry_run=False)
        raw_purge.pop("raw_dir", None)  # el resumen no debe llevar rutas locales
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
        "lang_balance_check": lang_check,
        "extra_eval": (
            {
                "files": [p.name for p in args.extra_eval_file],
                "texts": len(extra_eval_texts),
                "ngram_size": args.extra_eval_ngram_size,
                "bin_stride": args.extra_eval_bin_stride,
            }
            if extra_eval_texts is not None
            else None
        ),
        "missing_decontam": missing_decontam,
        "raw_purge": raw_purge,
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
    if args.strict_lang_balance and not lang_check["within_tolerance"]:
        logger.error("--strict-lang-balance: el balance ES/EN de train no cumple la tolerancia.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
