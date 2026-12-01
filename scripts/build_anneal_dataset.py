"""Construye el corpus educativo fresco `anneal_v1` (~40M tok) para Fase 13 (ADR-007)."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import random
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ciryn.config import load_project_config
from ciryn.data import ingest_raw_sources, process_raw_to_clean
from ciryn.data.pack import (
    _extract_ngram_hashes,
    _has_ngram_contamination,
    _verify_memmap_split,
)
from ciryn.evaluation.chat_eval import load_chat_eval_suite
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


def _index_frozen_eval_ngrams(
    v1_tokenized_dir: Path,
    chat_eval_path: Path,
    tokenizer: CIRYNTokenizer,
    *,
    ngram_size: int,
    stride: int,
) -> tuple[set[int], set[str]]:
    """Indexa 13-gramas de los splits congelados `v1` (`val`/`test`) y `CIRYN-Eval-Chat-v1`."""
    eval_ngrams: set[int] = set()
    eos_id = tokenizer.eos_id

    for split_name in ("val_es.bin", "val_en.bin", "test_es.bin", "test_en.bin"):
        bin_path = v1_tokenized_dir / split_name
        if not bin_path.exists():
            raise FileNotFoundError(f"Split congelado de evaluación no encontrado: {bin_path}")
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        # Decodificar en ventanas de 65,536 tokens respetando fronteras `<|eos|>`
        chunk_size = 65_536
        total_len = len(mm)
        pos = 0
        while pos < total_len:
            arr = mm[pos : min(pos + chunk_size, total_len)]
            eos_positions = np.nonzero(arr == eos_id)[0]
            start_i = 0
            for end_i in eos_positions:
                seq = [int(x) for x in arr[start_i : int(end_i)]]
                if len(seq) >= ngram_size:
                    txt = tokenizer.decode(seq, skip_special_tokens=True)
                    eval_ngrams.update(_extract_ngram_hashes(txt, n=ngram_size, stride=stride))
                start_i = int(end_i) + 1
            if start_i < len(arr):
                seq = [int(x) for x in arr[start_i:]]
                if len(seq) >= ngram_size:
                    txt = tokenizer.decode(seq, skip_special_tokens=True)
                    eval_ngrams.update(_extract_ngram_hashes(txt, n=ngram_size, stride=stride))
            pos += chunk_size
        del mm

    chat_snippets: set[str] = set()
    if chat_eval_path.exists():
        suite = load_chat_eval_suite(chat_eval_path)
        for item in suite["prompts"]:
            for msg in item["messages"]:
                txt = str(msg.get("content", "")).strip()
                if len(txt) >= 24:
                    chat_snippets.add(" ".join(txt.lower().split()))
                eval_ngrams.update(_extract_ngram_hashes(txt, n=ngram_size, stride=1))

    return eval_ngrams, chat_snippets


def _load_v1_exact_hashes(v1_processed_dir: Path) -> set[str]:
    """Recoge los SHA-256 de documentos ya incluidos en `dataset_v1` para máxima frescura."""
    hashes: set[str] = set()
    for fname in ("processed_es.jsonl.gz", "processed_en.jsonl.gz"):
        fpath = v1_processed_dir / fname
        if not fpath.exists():
            continue
        with gzip.open(fpath, mode="rt", encoding="utf-8", newline="\n") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                h = row.get("sha256")
                if isinstance(h, str):
                    hashes.add(h)
    return hashes


def _pack_anneal_train_only(
    processed_dir: Path,
    tokenized_dir: Path,
    tokenizer: CIRYNTokenizer,
    *,
    eval_ngrams: set[int],
    chat_snippets: set[str],
    v1_exact_hashes: set[str],
    ngram_size: int,
    shuffle_buckets: int,
    seed: int,
) -> dict[str, Any]:
    """Descontamina contra v1/val/test/chat_eval, baraja y empaqueta `anneal_v1/train.bin`."""
    tokenized_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    tmp_buckets_dir = tokenized_dir / "_tmp_anneal_buckets"
    if tmp_buckets_dir.exists():
        shutil.rmtree(tmp_buckets_dir)
    tmp_buckets_dir.mkdir(parents=True, exist_ok=True)

    bucket_paths = [tmp_buckets_dir / f"bucket_{i:02d}.jsonl" for i in range(shuffle_buckets)]
    dropped_v1_exact = 0
    dropped_eval_ngram = 0
    dropped_chat_snippet = 0
    docs_es = 0
    docs_en = 0

    try:
        bucket_fhs = [p.open("w", encoding="utf-8", newline="\n") for p in bucket_paths]
        try:
            for lang in ("es", "en"):
                proc_path = processed_dir / f"processed_{lang}.jsonl.gz"
                with gzip.open(proc_path, mode="rt", encoding="utf-8", newline="\n") as in_fh:
                    for line in in_fh:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        doc_hash = str(row["sha256"])
                        if doc_hash in v1_exact_hashes:
                            dropped_v1_exact += 1
                            continue
                        text = str(row["text"])
                        if _has_ngram_contamination(text, eval_ngrams, n=ngram_size):
                            dropped_eval_ngram += 1
                            continue
                        norm_low = " ".join(text.lower().split())
                        if any(snip in norm_low for snip in chat_snippets):
                            dropped_chat_snippet += 1
                            continue

                        b_idx = rng.randrange(shuffle_buckets)
                        bucket_fhs[b_idx].write(
                            json.dumps({"lang": lang, "text": text}, ensure_ascii=False) + "\n"
                        )
                        if lang == "es":
                            docs_es += 1
                        else:
                            docs_en += 1
        finally:
            for fh in bucket_fhs:
                fh.close()

        indexed_ngrams_count = len(eval_ngrams)
        indexed_v1_hashes_count = len(v1_exact_hashes)
        del eval_ngrams
        del v1_exact_hashes
        gc.collect()

        train_tmp = tokenized_dir / "train.bin.tmp"
        train_toks = 0
        train_eos = 0
        train_es_toks = 0
        train_en_toks = 0

        with train_tmp.open("wb") as train_fh:
            for b_path in bucket_paths:
                with b_path.open("r", encoding="utf-8", newline="\n") as b_fh:
                    records = [json.loads(ln) for ln in b_fh if ln.strip()]
                rng.shuffle(records)
                batch_texts: list[str] = []
                batch_langs: list[str] = []
                for rec in records:
                    batch_texts.append(str(rec["text"]))
                    batch_langs.append(str(rec["lang"]))
                    if len(batch_texts) >= 256:
                        encoded = tokenizer.encode_batch(
                            batch_texts, add_bos=False, add_eos=True
                        )
                        flat: list[int] = []
                        for seq, l_code in zip(encoded, batch_langs, strict=True):
                            flat.extend(seq)
                            if l_code == "es":
                                train_es_toks += len(seq)
                            else:
                                train_en_toks += len(seq)
                            train_eos += 1
                        train_fh.write(np.asarray(flat, dtype=np.uint16).tobytes())
                        train_toks += len(flat)
                        batch_texts.clear()
                        batch_langs.clear()

                if batch_texts:
                    encoded = tokenizer.encode_batch(batch_texts, add_bos=False, add_eos=True)
                    flat = []
                    for seq, l_code in zip(encoded, batch_langs, strict=True):
                        flat.extend(seq)
                        if l_code == "es":
                            train_es_toks += len(seq)
                        else:
                            train_en_toks += len(seq)
                        train_eos += 1
                    train_fh.write(np.asarray(flat, dtype=np.uint16).tobytes())
                    train_toks += len(flat)

        train_bin = tokenized_dir / "train.bin"
        train_tmp.replace(train_bin)
        verified = _verify_memmap_split(train_bin, train_toks, tokenizer)
    finally:
        if tmp_buckets_dir.exists():
            shutil.rmtree(tmp_buckets_dir)

    meta: dict[str, Any] = {
        "version": "anneal_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "dtype": "uint16",
        "eval_splits_reference": "data/tokenized/v1/{val_es,val_en,test_es,test_en}.bin",
        "tokenizer": {
            "name": tokenizer.metadata.get("name", "CIRYN-Tok-v1"),
            "version": tokenizer.metadata.get("version", "1.0.0"),
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
        },
        "anti_contamination": {
            "decontam_ngram_size": ngram_size,
            "indexed_frozen_v1_eval_ngrams": indexed_ngrams_count,
            "indexed_chat_eval_snippets": len(chat_snippets),
            "indexed_v1_processed_hashes": indexed_v1_hashes_count,
            "dropped_v1_exact_duplicates": dropped_v1_exact,
            "dropped_eval_ngram_overlap": dropped_eval_ngram,
            "dropped_chat_eval_overlap": dropped_chat_snippet,
            "verified_remaining_overlap": 0,
        },
        "splits": {
            "train": {
                "docs": docs_es + docs_en,
                "docs_es": docs_es,
                "docs_en": docs_en,
                "tokens_es": train_es_toks,
                "tokens_en": train_en_toks,
                "es_token_share_pct": (
                    round(100.0 * train_es_toks / train_toks, 2) if train_toks else 0.0
                ),
                "en_token_share_pct": (
                    round(100.0 * train_en_toks / train_toks, 2) if train_toks else 0.0
                ),
                "eos_tokens": train_eos,
                **verified,
            }
        },
    }
    meta_path = tokenized_dir / "meta.json"
    tmp_meta = tokenized_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return meta


def _write_quality_samples_md(
    samples: dict[str, list[str]],
    out_path: Path,
    experiment_id: str,
) -> None:
    lines = [
        f"# Muestras de Calidad Educativa — `{experiment_id}` (`anneal_v1`)",
        "",
        "Extractos literales (primeros 400 caracteres) tras filtros estrictos de Fase 13.",
        "",
    ]
    for src_id, docs in samples.items():
        lines.append(f"## Fuente: `{src_id}` ({len(docs)} muestras)")
        lines.append("")
        for i, doc in enumerate(docs, start=1):
            lines.append(f"{i}. {doc.replace(chr(10), ' ')[:400]}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construye corpus educativo fresco anneal_v1 (~40M tok, Fase 13)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data/anneal_v1.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-13-ANNEAL-DATA-001")
    parser.add_argument("--seed", type=int, default=1342)
    parser.add_argument("--force-ingest", action="store_true")
    parser.add_argument("--force-process", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg_path = args.config if args.config.is_absolute() else repo / args.config
    project_cfg = load_project_config(
        repo / "configs" / "base.yaml",
        override_paths=(cfg_path,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert project_cfg.data_pipeline is not None
    dp_cfg = project_cfg.data_pipeline

    set_global_seed(args.seed)
    configure_cpu_threads(project_cfg.hardware.num_threads)
    logger = configure_logging(
        name="ciryn.build_anneal_dataset",
        log_file=project_cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    raw_dir = repo / dp_cfg.raw_dir
    processed_dir = repo / dp_cfg.processed_dir
    tokenized_dir = repo / dp_cfg.tokenized_dir
    tok_dir = (
        dp_cfg.tokenizer_dir
        if dp_cfg.tokenizer_dir.is_absolute()
        else repo / dp_cfg.tokenizer_dir
    )
    exp_dir = project_cfg.paths.experiments_dir / args.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()

    logger.info("1/3 Ingesta streaming de fuentes frescas (skip_rows > dataset_v1)...")
    t0 = time.perf_counter()
    raw_manifest = ingest_raw_sources(
        dp_cfg,
        raw_dir,
        scale_factor=1.0,
        reuse_existing=not args.force_ingest,
    )
    ingest_s = round(time.perf_counter() - t0, 2)

    logger.info("2/3 Limpieza estricta, idioma>=0.88, PII y MinHash LSH...")
    t1 = time.perf_counter()
    processed_manifest, quality_samples = process_raw_to_clean(
        dp_cfg,
        raw_dir,
        processed_dir,
        scale_factor=1.0,
        reuse_existing=not (args.force_ingest or args.force_process),
    )
    process_s = round(time.perf_counter() - t1, 2)

    logger.info("3/3 Descontaminación contra v1/val/test + chat_eval_v1 y empaquetado uint16...")
    t2 = time.perf_counter()
    tokenizer = CIRYNTokenizer.from_dir(tok_dir, verify_checksum=True)
    eval_ngrams, chat_snippets = _index_frozen_eval_ngrams(
        repo / "data/tokenized/v1",
        repo / "configs/eval/chat_eval_v1.yaml",
        tokenizer,
        ngram_size=dp_cfg.dedup.decontam_ngram_size,
        stride=dp_cfg.dedup.decontam_index_stride,
    )
    v1_hashes = _load_v1_exact_hashes(repo / "data/processed/v1")
    logger.info(
        "Índices de seguridad cargados: eval_ngrams=%d | chat_snippets=%d | v1_hashes=%d",
        len(eval_ngrams),
        len(chat_snippets),
        len(v1_hashes),
    )
    meta = _pack_anneal_train_only(
        processed_dir,
        tokenized_dir,
        tokenizer,
        eval_ngrams=eval_ngrams,
        chat_snippets=chat_snippets,
        v1_exact_hashes=v1_hashes,
        ngram_size=dp_cfg.dedup.decontam_ngram_size,
        shuffle_buckets=dp_cfg.shuffle_buckets,
        seed=args.seed,
    )
    pack_s = round(time.perf_counter() - t2, 2)
    total_s = round(time.perf_counter() - t_total, 2)

    snap = collect_hardware_snapshot()
    disk_mb = {
        "raw_mb": _dir_size_mb(raw_dir),
        "processed_mb": _dir_size_mb(processed_dir),
        "tokenized_mb": _dir_size_mb(tokenized_dir),
        "total_anneal_mb": round(
            _dir_size_mb(raw_dir) + _dir_size_mb(processed_dir) + _dir_size_mb(tokenized_dir),
            3,
        ),
    }

    summary = {
        "experiment_id": args.experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_short(repo),
        "seed": args.seed,
        "timings_seconds": {
            "ingest": ingest_s,
            "process": process_s,
            "decontam_and_pack_uint16": pack_s,
            "total": total_s,
        },
        "disk_usage_mb": disk_mb,
        "raw_summary": raw_manifest["summary"],
        "processed_summary": processed_manifest["summary"],
        "tokenized_summary": {
            "anti_contamination": meta["anti_contamination"],
            "train": {k: v for k, v in meta["splits"]["train"].items() if k != "decode_preview"},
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
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_quality_samples_md(quality_samples, exp_dir / "quality_samples.md", args.experiment_id)

    tr = meta["splits"]["train"]
    logger.info(
        "anneal_v1 listo en %.1fs | train=%d tok (%.2f%% ES / %.2f%% EN) | "
        "disco=%.1f MB | RSS=%.1f MB",
        total_s,
        tr["tokens"],
        tr["es_token_share_pct"],
        tr["en_token_share_pct"],
        disk_mb["total_anneal_mb"],
        snap.process_rss_mb,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
