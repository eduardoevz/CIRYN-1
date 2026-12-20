"""Ingesta streaming reanudable e inmutable hacia `data/raw/v1/` con SHA-256 (Regla 11)."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ciryn._optional import import_data_extra
from ciryn.config.schema import DataPipelineConfig, DataSourceConfig

logger = logging.getLogger("ciryn.data.ingest")

_FALLBACK_TEXT_FIELDS = ("text", "complete_text", "content")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_text_field(row: dict[str, Any], preferred: str) -> str | None:
    val = row.get(preferred)
    if isinstance(val, str) and val.strip():
        return val
    for alt in _FALLBACK_TEXT_FIELDS:
        if alt != preferred:
            alt_val = row.get(alt)
            if isinstance(alt_val, str) and alt_val.strip():
                return alt_val
    return None


def _ingest_single_source(
    src: DataSourceConfig,
    out_path: Path,
    *,
    raw_target_mb: float,
    max_retries: int = 5,
) -> dict[str, Any]:
    target_bytes = int(raw_target_mb * 1024 * 1024)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    load_kwargs: dict[str, Any] = {"split": src.split, "streaming": True}
    if src.hf_config and src.hf_config != "default":
        load_kwargs["name"] = src.hf_config
    if src.revision is not None:
        load_kwargs["revision"] = src.revision

    logger.info(
        "Ingesta streaming %s (%s / %s, revision=%s, shard=%d/%d, skip=%d) "
        "-> objetivo crudo %.2f MB",
        src.id,
        src.hf_repo,
        src.hf_config,
        src.revision or "<sin fijar>",
        src.shard_index,
        src.shard_num,
        src.skip_rows,
        raw_target_mb,
    )

    written_docs = 0
    written_utf8_bytes = 0
    scanned_rows = 0
    t0 = time.perf_counter()

    for attempt in range(1, max_retries + 1):
        try:
            load_dataset = import_data_extra("datasets", feature="La ingesta").load_dataset
            stream = load_dataset(src.hf_repo, **load_kwargs)
            if src.shard_num > 1:
                stream = stream.shard(num_shards=src.shard_num, index=src.shard_index)
            skip_offset = src.skip_rows + scanned_rows
            row_iter = (
                itertools.islice(stream, skip_offset, None)
                if skip_offset > 0
                else iter(stream)
            )
            mode: Literal["at", "wt"] = "at" if attempt > 1 and tmp_path.exists() else "wt"
            with gzip.open(tmp_path, mode=mode, encoding="utf-8", compresslevel=1) as fh:
                for row in row_iter:
                    if written_utf8_bytes >= target_bytes:
                        break
                    scanned_rows += 1
                    text = _extract_text_field(row, src.text_field)
                    if text is None:
                        continue
                    record = json.dumps(
                        {"text": text, "source": src.id, "lang": src.language},
                        ensure_ascii=False,
                    )
                    fh.write(record + "\n")
                    written_utf8_bytes += len(text.encode("utf-8"))
                    written_docs += 1
            break
        except Exception as exc:  # noqa: BLE001
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Fallo de ingesta en {src.id} tras {max_retries} intentos: {exc}"
                ) from exc
            wait_s = min(2**attempt, 30)
            logger.warning(
                "Error temporal en %s (intento %d/%d): %s. Reintentando en %ds...",
                src.id,
                attempt,
                max_retries,
                exc,
                wait_s,
            )
            time.sleep(wait_s)

    tmp_path.replace(out_path)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "id": src.id,
        "hf_repo": src.hf_repo,
        "hf_config": src.hf_config,
        "revision": src.revision,
        "split": src.split,
        "category": src.category,
        "language": src.language,
        "license": src.license,
        "file": out_path.name,
        "shard_num": src.shard_num,
        "shard_index": src.shard_index,
        "skip_rows": src.skip_rows,
        "scanned_rows": scanned_rows,
        "written_docs": written_docs,
        "utf8_bytes": written_utf8_bytes,
        "utf8_mb": round(written_utf8_bytes / (1024 * 1024), 3),
        "compressed_bytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
        "elapsed_seconds": elapsed_s,
    }


def _load_verified_source_entry(
    raw_dir: Path,
    existing_sources: dict[str, dict[str, Any]],
    src: DataSourceConfig,
) -> dict[str, Any] | None:
    entry = existing_sources.get(src.id)
    if entry is None:
        return None
    if entry.get("revision") != src.revision:
        return None
    file_path = raw_dir / str(entry.get("file", ""))
    if not file_path.exists():
        return None
    if _sha256_file(file_path) != entry.get("sha256"):
        return None
    return entry


def ingest_raw_sources(
    cfg: DataPipelineConfig,
    raw_dir: Path,
    *,
    scale_factor: float = 1.0,
    reuse_existing: bool = True,
    require_revision: bool = False,
) -> dict[str, Any]:
    """Ingesta y verifica todas las fuentes crudas hacia `raw_dir` de forma reanudable.

    Con `require_revision=True` toda fuente debe fijar `revision` (commit/tag de HF);
    si falta alguna se lanza `ValueError` antes de crear nada o descargar.
    """
    if require_revision:
        unpinned = [s.id for s in cfg.sources if s.revision is None]
        if unpinned:
            raise ValueError(
                "require_revision=True pero estas fuentes no fijan `revision`: "
                + ", ".join(unpinned)
            )
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "raw_manifest.json"

    existing_sources: dict[str, dict[str, Any]] = {}
    if reuse_existing and manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in prev.get("sources", []):
            existing_sources[str(item["id"])] = item

    results: list[dict[str, Any]] = []
    for src in cfg.sources:
        out_path = raw_dir / f"{src.id}.jsonl.gz"
        if reuse_existing:
            verified = _load_verified_source_entry(raw_dir, existing_sources, src)
            if verified is not None:
                logger.info("Reutilizando shard crudo verificado SHA-256: %s", out_path.name)
                results.append(verified)
                continue

        target_mb = max(0.25, src.raw_target_mb * scale_factor)
        entry = _ingest_single_source(src, out_path, raw_target_mb=target_mb)
        results.append(entry)

        # Persistir manifiesto incremental tras cada fuente para reanudación segura
        partial_manifest = {
            "version": cfg.version,
            "created_at": datetime.now(UTC).isoformat(),
            "scale_factor": scale_factor,
            "sources": results,
        }
        tmp_manifest = raw_dir / "raw_manifest.json.tmp"
        tmp_manifest.write_text(
            json.dumps(partial_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )
        tmp_manifest.replace(manifest_path)

    total_utf8_mb = round(sum(r["utf8_bytes"] for r in results) / (1024 * 1024), 3)
    total_disk_mb = round(sum(r["compressed_bytes"] for r in results) / (1024 * 1024), 3)
    manifest: dict[str, Any] = {
        "version": cfg.version,
        "created_at": datetime.now(UTC).isoformat(),
        "scale_factor": scale_factor,
        "summary": {
            "total_sources": len(results),
            "total_docs": sum(r["written_docs"] for r in results),
            "total_utf8_mb": total_utf8_mb,
            "total_compressed_mb": total_disk_mb,
        },
        "sources": results,
    }
    tmp_manifest = raw_dir / "raw_manifest.json.tmp"
    tmp_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    tmp_manifest.replace(manifest_path)
    return manifest
