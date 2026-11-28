"""Script reproducible de Fase 02: muestra ES/EN, entrenamiento CIRYN-Tok-v1 y evaluación."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.tokenizer import (
    CIRYNTokenizer,
    collect_bilingual_sample,
    evaluate_tokenizer,
    iter_jsonl_texts,
    save_tokenizer_artifacts,
    train_bpe_tokenizer,
    train_unigram_baseline,
)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena y evalúa CIRYN-Tok-v1 (Fase 02).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tokenizer/bpe_16k_es_en.yaml"),
        help="Ruta al archivo YAML de configuración del tokenizador.",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=f"EXP-02-{datetime.now(UTC).strftime('%Y%m%d')}-001",
        help="Identificador único del experimento (Regla 9).",
    )
    parser.add_argument(
        "--force-resample",
        action="store_true",
        help="Re-descarga la muestra desde Hugging Face aunque exista manifiesto válido.",
    )
    parser.add_argument(
        "--skip-unigram",
        action="store_true",
        help="Omite la comparativa opcional Unigram 16K (Act. 2.5).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    logger = configure_logging(name="ciryn.train_tokenizer")

    cfg_path = args.config if args.config.is_absolute() else repo_root / args.config
    project_cfg = load_project_config(
        repo_root / "configs" / "base.yaml",
        override_paths=(cfg_path,),
        env_file=repo_root / ".env",
        resolve_root=repo_root,
    )
    if project_cfg.tokenizer is None:
        raise RuntimeError("La configuración cargada no incluye la sección `tokenizer`.")

    tok_cfg = project_cfg.tokenizer
    set_global_seed(project_cfg.project.seed)
    configure_cpu_threads(project_cfg.hardware.num_threads)

    sample_dir = (
        tok_cfg.sample_dir if tok_cfg.sample_dir.is_absolute() else repo_root / tok_cfg.sample_dir
    )
    artifact_dir = (
        tok_cfg.artifact_dir
        if tok_cfg.artifact_dir.is_absolute()
        else repo_root / tok_cfg.artifact_dir
    )
    exp_dir = project_cfg.paths.experiments_dir / args.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Recolectar / verificar muestra bilingüe (55% ES / 45% EN)
    t_sample_0 = time.perf_counter()
    manifest = collect_bilingual_sample(
        tok_cfg,
        sample_dir,
        reuse_existing=not args.force_resample,
    )
    sample_elapsed_s = round(time.perf_counter() - t_sample_0, 2)
    logger.info(
        "Muestra lista en %.2fs: train=%.2f MB (%.1f%% ES / %.1f%% EN), "
        "eval=%.2f MB ES / %.2f MB EN",
        sample_elapsed_s,
        manifest["summary"]["train_total_mb"],
        manifest["summary"]["train_es_share_pct"],
        manifest["summary"]["train_en_share_pct"],
        manifest["summary"]["eval_es_mb"],
        manifest["summary"]["eval_en_mb"],
    )

    train_files = (sample_dir / "train_es.jsonl", sample_dir / "train_en.jsonl")
    eval_es_texts = list(iter_jsonl_texts((sample_dir / "eval_es.jsonl",)))
    eval_en_texts = list(iter_jsonl_texts((sample_dir / "eval_en.jsonl",)))

    # 2. Entrenar CIRYN-Tok-v1 (Byte-Level BPE 16,384)
    logger.info("Entrenando %s (Byte-Level BPE, V=%d)...", tok_cfg.name, tok_cfg.vocab_size)
    t_bpe_0 = time.perf_counter()
    bpe_tokenizer = train_bpe_tokenizer(iter_jsonl_texts(train_files), tok_cfg)
    bpe_train_s = round(time.perf_counter() - t_bpe_0, 2)
    snap_after_bpe = collect_hardware_snapshot()

    # 3. Evaluar Byte-Level BPE en held-out ES/EN + suite round-trip
    bpe_eval = evaluate_tokenizer(
        bpe_tokenizer,
        eval_es_texts,
        eval_en_texts,
        tok_cfg.special_tokens,
        unk_token_id=None,
    )
    logger.info(
        "BPE-16K entrenado en %.2fs (RSS=%.1f MB) | fert ES=%.4f EN=%.4f ratio=%.4f | RT=%.2f%%",
        bpe_train_s,
        snap_after_bpe.process_rss_mb,
        bpe_eval["es"]["fertility_tokens_per_word"],
        bpe_eval["en"]["fertility_tokens_per_word"],
        bpe_eval["fertility_ratio_es_en"],
        bpe_eval["roundtrip_suite"]["exact_match_pct"],
    )

    # 4. Guardar artefactos congelados con SHA-256 y verificar carga limpia
    checksums = save_tokenizer_artifacts(
        bpe_tokenizer,
        tok_cfg,
        artifact_dir,
        metadata={
            "experiment_id": args.experiment_id,
            "created_at": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit_short(repo_root),
            "seed": project_cfg.project.seed,
            "sample_summary": manifest["summary"],
            "sources": [
                {"id": s["id"], "hf_repo": s["hf_repo"], "license": s["license"]}
                for s in manifest["sources"]
            ],
            "eval_metrics": bpe_eval,
        },
    )
    loaded = CIRYNTokenizer.from_dir(artifact_dir, verify_checksum=True)
    if loaded.vocab_size != tok_cfg.vocab_size:
        raise RuntimeError(
            f"Tamaño de vocabulario inesperado: {loaded.vocab_size} != {tok_cfg.vocab_size}"
        )

    # 5. Comparativa opcional Unigram 16K sobre la misma muestra (Act. 2.5)
    unigram_report: dict[str, Any] | None = None
    if tok_cfg.run_unigram_comparison and not args.skip_unigram:
        logger.info("Ejecutando comparativa experimental Unigram 16K (Act. 2.5)...")
        t_uni_0 = time.perf_counter()
        uni_tok, uni_unk_id = train_unigram_baseline(iter_jsonl_texts(train_files), tok_cfg)
        uni_train_s = round(time.perf_counter() - t_uni_0, 2)
        uni_eval = evaluate_tokenizer(
            uni_tok,
            eval_es_texts,
            eval_en_texts,
            tok_cfg.special_tokens,
            unk_token_id=uni_unk_id,
        )
        unigram_report = {
            "algorithm": "unigram_metaspace",
            "train_seconds": uni_train_s,
            "eval_metrics": uni_eval,
        }
        logger.info(
            "Unigram-16K en %.2fs | fert ES=%.4f EN=%.4f ratio=%.4f | "
            "UNK(ES=%d, EN=%d) | RT=%.2f%%",
            uni_train_s,
            uni_eval["es"]["fertility_tokens_per_word"],
            uni_eval["en"]["fertility_tokens_per_word"],
            uni_eval["fertility_ratio_es_en"],
            uni_eval["es"]["unk_count"],
            uni_eval["en"]["unk_count"],
            uni_eval["roundtrip_suite"]["exact_match_pct"],
        )

    # 6. Guardar registro completo del experimento (Regla 9)
    final_snapshot = collect_hardware_snapshot()
    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_short(repo_root),
        "seed": project_cfg.project.seed,
        "sample_elapsed_seconds": sample_elapsed_s,
        "sample_manifest_summary": manifest["summary"],
        "bpe_16k": {
            "train_seconds": bpe_train_s,
            "artifact_dir": str(artifact_dir.relative_to(repo_root)),
            "checksums": checksums,
            "tokenizer_json_bytes": (artifact_dir / "tokenizer.json").stat().st_size,
            "eval_metrics": bpe_eval,
        },
        "unigram_16k_comparison": unigram_report,
        "hardware_snapshot": final_snapshot.to_dict(),
    }

    (exp_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (exp_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
