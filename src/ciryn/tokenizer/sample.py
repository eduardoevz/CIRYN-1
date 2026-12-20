"""Recolección streaming auditable de muestra bilingüe (55% ES / 45% EN) para CIRYN-Tok-v1."""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn._optional import import_data_extra
from ciryn.config.schema import TokenizerConfig, TokenizerSourceConfig

logger = logging.getLogger("ciryn.tokenizer.sample")


def normalize_document(text: str, *, max_doc_chars: int = 25000) -> str:
    """Normaliza a Unicode NFC, limpia saltos CRLF/nulos y acota longitud preservando palabras."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = unicodedata.normalize("NFC", cleaned)
    if len(cleaned) > max_doc_chars:
        cut = cleaned[:max_doc_chars]
        last_space = cut.rfind(" ")
        cleaned = cut[:last_space].rstrip() if last_space > max_doc_chars // 2 else cut.rstrip()
    return cleaned


def _detect_lang_code(text: str) -> tuple[str, float]:
    """Detecta idioma sobre un fragmento corto sin saltos de línea usando `fast-langdetect`."""
    snippet = " ".join(text[:300].split())
    if not snippet:
        return "", 0.0
    fast_langdetect = import_data_extra("fast_langdetect", feature="El muestreo del tokenizador")
    result = fast_langdetect.detect(snippet, low_memory=True)
    if isinstance(result, list):
        item = result[0] if result else {}
    else:
        item = result
    lang = str(item.get("lang", "")).lower().strip()
    score = float(item.get("score", 0.0))
    return lang, score


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_existing_manifest(sample_dir: Path) -> dict[str, Any] | None:
    manifest_path = sample_dir / "sample_manifest.json"
    if not manifest_path.exists():
        return None
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        return None
    for name, info in files.items():
        path = sample_dir / name
        if not path.exists():
            return None
        if _sha256_file(path) != info.get("sha256"):
            return None
    return manifest


def _collect_for_source(
    src: TokenizerSourceConfig,
    cfg: TokenizerConfig,
    seen_hashes: set[str],
    train_fh: Any,
    eval_fh: Any,
) -> dict[str, Any]:
    train_target_bytes = int(src.train_target_mb * 1024 * 1024)
    eval_target_bytes = int(src.eval_target_mb * 1024 * 1024)

    train_bytes = 0
    eval_bytes = 0
    train_docs = 0
    eval_docs = 0
    scanned = 0
    rejected_short = 0
    rejected_lang = 0
    rejected_dup = 0

    logger.info(
        "Streaming %s (%s / %s) -> objetivo train=%.1f MB, eval=%.1f MB",
        src.id,
        src.hf_repo,
        src.hf_config,
        src.train_target_mb,
        src.eval_target_mb,
    )
    load_dataset = import_data_extra("datasets", feature="El muestreo del tokenizador").load_dataset
    stream = load_dataset(src.hf_repo, name=src.hf_config, split=src.split, streaming=True)

    for row in stream:
        if train_bytes >= train_target_bytes and eval_bytes >= eval_target_bytes:
            break
        scanned += 1
        raw_text = row.get(src.text_field)
        if not isinstance(raw_text, str):
            continue

        doc = normalize_document(raw_text, max_doc_chars=cfg.max_doc_chars)
        if len(doc) < cfg.min_doc_chars:
            rejected_short += 1
            continue

        lang, score = _detect_lang_code(doc)
        if lang != src.language or score < cfg.lang_confidence_threshold:
            rejected_lang += 1
            continue

        doc_hash = _sha256_text(doc)
        if doc_hash in seen_hashes:
            rejected_dup += 1
            continue
        seen_hashes.add(doc_hash)

        doc_bytes = len(doc.encode("utf-8"))
        record = json.dumps(
            {"text": doc, "source": src.id, "lang": src.language, "sha256": doc_hash},
            ensure_ascii=False,
        )
        if train_bytes < train_target_bytes:
            train_fh.write(record + "\n")
            train_bytes += doc_bytes
            train_docs += 1
        elif eval_bytes < eval_target_bytes:
            eval_fh.write(record + "\n")
            eval_bytes += doc_bytes
            eval_docs += 1

    return {
        "id": src.id,
        "hf_repo": src.hf_repo,
        "hf_config": src.hf_config,
        "split": src.split,
        "language": src.language,
        "license": src.license,
        "scanned_docs": scanned,
        "train_docs": train_docs,
        "train_bytes": train_bytes,
        "train_mb": round(train_bytes / (1024 * 1024), 3),
        "eval_docs": eval_docs,
        "eval_bytes": eval_bytes,
        "eval_mb": round(eval_bytes / (1024 * 1024), 3),
        "rejected_short": rejected_short,
        "rejected_lang": rejected_lang,
        "rejected_dup": rejected_dup,
    }


def collect_bilingual_sample(
    cfg: TokenizerConfig,
    sample_dir: Path,
    *,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Recolecta muestras disjuntas train/eval ES y EN con manifiesto SHA-256."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    if reuse_existing:
        existing = _verify_existing_manifest(sample_dir)
        if existing is not None:
            logger.info("Reutilizando muestra verificada SHA-256 en %s", sample_dir)
            return existing

    train_es_path = sample_dir / "train_es.jsonl"
    train_en_path = sample_dir / "train_en.jsonl"
    eval_es_path = sample_dir / "eval_es.jsonl"
    eval_en_path = sample_dir / "eval_en.jsonl"

    seen_hashes: set[str] = set()
    source_stats: list[dict[str, Any]] = []

    with (
        train_es_path.open("w", encoding="utf-8", newline="\n") as train_es_fh,
        train_en_path.open("w", encoding="utf-8", newline="\n") as train_en_fh,
        eval_es_path.open("w", encoding="utf-8", newline="\n") as eval_es_fh,
        eval_en_path.open("w", encoding="utf-8", newline="\n") as eval_en_fh,
    ):
        for src in cfg.sources:
            train_fh = train_es_fh if src.language == "es" else train_en_fh
            eval_fh = eval_es_fh if src.language == "es" else eval_en_fh
            stats = _collect_for_source(src, cfg, seen_hashes, train_fh, eval_fh)
            source_stats.append(stats)

    # Verificar 0 solapamiento exacto entre train y eval
    train_hashes = {
        json.loads(line)["sha256"]
        for p in (train_es_path, train_en_path)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line
    }
    eval_hashes = {
        json.loads(line)["sha256"]
        for p in (eval_es_path, eval_en_path)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line
    }
    overlap_count = len(train_hashes & eval_hashes)
    if overlap_count != 0:
        raise RuntimeError(f"Contaminación detectada entre train y eval: {overlap_count} docs.")

    train_es_bytes = sum(s["train_bytes"] for s in source_stats if s["language"] == "es")
    train_en_bytes = sum(s["train_bytes"] for s in source_stats if s["language"] == "en")
    total_train_bytes = train_es_bytes + train_en_bytes

    eval_es_bytes = sum(s["eval_bytes"] for s in source_stats if s["language"] == "es")
    eval_en_bytes = sum(s["eval_bytes"] for s in source_stats if s["language"] == "en")

    files_meta: dict[str, dict[str, Any]] = {}
    for path in (train_es_path, train_en_path, eval_es_path, eval_en_path):
        files_meta[path.name] = {
            "bytes_on_disk": path.stat().st_size,
            "sha256": _sha256_file(path),
        }

    manifest: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "tokenizer_name": cfg.name,
        "normalization": cfg.normalization,
        "lang_confidence_threshold": cfg.lang_confidence_threshold,
        "train_eval_exact_overlap": overlap_count,
        "summary": {
            "train_es_mb": round(train_es_bytes / (1024 * 1024), 3),
            "train_en_mb": round(train_en_bytes / (1024 * 1024), 3),
            "train_total_mb": round(total_train_bytes / (1024 * 1024), 3),
            "train_es_share_pct": (
                round(100.0 * train_es_bytes / total_train_bytes, 2) if total_train_bytes else 0.0
            ),
            "train_en_share_pct": (
                round(100.0 * train_en_bytes / total_train_bytes, 2) if total_train_bytes else 0.0
            ),
            "eval_es_mb": round(eval_es_bytes / (1024 * 1024), 3),
            "eval_en_mb": round(eval_en_bytes / (1024 * 1024), 3),
            "train_total_docs": len(train_hashes),
            "eval_total_docs": len(eval_hashes),
        },
        "sources": source_stats,
        "files": files_meta,
    }

    manifest_path = sample_dir / "sample_manifest.json"
    tmp_path = sample_dir / "sample_manifest.json.tmp"
    tmp_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    tmp_path.replace(manifest_path)
    return manifest


def iter_jsonl_texts(paths: tuple[Path, ...]) -> Iterator[str]:
    """Itera textos desde archivos JSONL con consumo constante de memoria."""
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield str(json.loads(line)["text"])
