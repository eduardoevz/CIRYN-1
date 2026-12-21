"""Ingesta streaming reanudable e inmutable hacia `data/raw/v1/` con SHA-256 (Regla 11)."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import logging
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from ciryn._optional import import_data_extra
from ciryn.config.schema import DataPipelineConfig, DataSourceConfig

logger = logging.getLogger("ciryn.data.ingest")

_FALLBACK_TEXT_FIELDS = ("text", "complete_text", "content")
_RAW_EXTENSIONS: dict[str, str] = {"jsonl_gz": ".jsonl.gz", "parquet": ".parquet"}
_PARQUET_BATCH_ROWS = 1024
_MANIFEST_NAME = "raw_manifest.json"


def raw_shard_name(source_id: str, storage_format: str) -> str:
    """Nombre del shard crudo de una fuente según el formato de almacenamiento."""
    try:
        return f"{source_id}{_RAW_EXTENSIONS[storage_format]}"
    except KeyError:
        raise ValueError(f"storage_format desconocido: {storage_format!r}") from None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    tmp.replace(path)


class _RawParquetSink:
    """Escribe filas crudas `text/source/lang` en lotes con `ParquetWriter` (zstd)."""

    def __init__(self, path: Path) -> None:
        pa = import_data_extra("pyarrow", feature="El formato Parquet")
        pq = import_data_extra("pyarrow.parquet", feature="El formato Parquet")
        self._pa = pa
        self._schema = pa.schema(
            [
                pa.field("text", pa.string(), nullable=False),
                pa.field("source", pa.string(), nullable=False),
                pa.field("lang", pa.string(), nullable=False),
            ]
        )
        self._writer = pq.ParquetWriter(str(path), self._schema, compression="zstd")
        self._rows: list[dict[str, str]] = []

    def write(self, row: dict[str, str]) -> None:
        self._rows.append(row)
        if len(self._rows) >= _PARQUET_BATCH_ROWS:
            self.flush()

    def flush(self) -> None:
        if self._rows:
            batch = self._pa.RecordBatch.from_pylist(self._rows, schema=self._schema)
            self._writer.write_batch(batch)
            self._rows = []

    def close(self) -> None:
        self.flush()
        self._writer.close()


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
    storage_format: str = "jsonl_gz",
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

    # Parquet no admite anexar a un archivo cerrado: el escritor sigue abierto entre
    # reintentos y las filas ya leídas se vuelcan antes de reintentar.
    sink = _RawParquetSink(tmp_path) if storage_format == "parquet" else None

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
            if sink is not None:
                for row in row_iter:
                    if written_utf8_bytes >= target_bytes:
                        break
                    scanned_rows += 1
                    text = _extract_text_field(row, src.text_field)
                    if text is None:
                        continue
                    sink.write({"text": text, "source": src.id, "lang": src.language})
                    written_utf8_bytes += len(text.encode("utf-8"))
                    written_docs += 1
                sink.close()
                break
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
            if sink is not None:
                sink.flush()
            if attempt >= max_retries:
                if sink is not None:
                    sink.close()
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
        "raw_target_mb": raw_target_mb,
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
    expected_file: str,
    *,
    raw_target_mb: float,
) -> dict[str, Any] | None:
    """Devuelve la entrada del manifiesto si el shard existe, es íntegro y sigue vigente.

    `raw_target_mb` es el objetivo efectivo (ya escalado). Los manifiestos anteriores a
    este campo solo se reutilizan si el shard alcanzó ese volumen.
    """
    entry = existing_sources.get(src.id)
    if entry is None:
        return None
    if entry.get("revision") != src.revision:
        return None
    selection = (
        entry.get("shard_num", 1),
        entry.get("shard_index", 0),
        entry.get("skip_rows", 0),
    )
    if selection != (src.shard_num, src.shard_index, src.skip_rows):
        return None
    recorded_target = entry.get("raw_target_mb")
    if recorded_target is None:
        if int(entry.get("utf8_bytes", 0)) < int(raw_target_mb * 1024 * 1024):
            return None
    elif not math.isclose(float(recorded_target), raw_target_mb, rel_tol=1e-9):
        return None
    if entry.get("file") != expected_file:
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

    Si se reutiliza algún shard, el manifiesto conserva `created_at` y el vencimiento
    originales: volver a ejecutar la ingesta no alarga el plazo de borrado de la Capa 1.
    """
    if require_revision:
        unpinned = [s.id for s in cfg.sources if s.revision is None]
        if unpinned:
            raise ValueError(
                "require_revision=True pero estas fuentes no fijan `revision`: "
                + ", ".join(unpinned)
            )
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / _MANIFEST_NAME

    existing_sources: dict[str, dict[str, Any]] = {}
    prev: dict[str, Any] = {}
    if reuse_existing and manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in prev.get("sources", []):
            existing_sources[str(item["id"])] = item

    results: list[dict[str, Any]] = []
    reused_any = False
    for src in cfg.sources:
        out_path = raw_dir / raw_shard_name(src.id, cfg.storage_format)
        target_mb = max(0.25, src.raw_target_mb * scale_factor)
        if reuse_existing:
            verified = _load_verified_source_entry(
                raw_dir, existing_sources, src, out_path.name, raw_target_mb=target_mb
            )
            if verified is not None:
                logger.info("Reutilizando shard crudo verificado SHA-256: %s", out_path.name)
                results.append(verified)
                reused_any = True
                continue

        entry = _ingest_single_source(
            src, out_path, raw_target_mb=target_mb, storage_format=cfg.storage_format
        )
        results.append(entry)

        # Persistir manifiesto incremental tras cada fuente para reanudación segura
        partial_created = _manifest_created_at(prev if reused_any else {})
        partial_manifest: dict[str, Any] = {
            "version": cfg.version,
            "created_at": partial_created.isoformat(),
            "scale_factor": scale_factor,
            "storage_format": cfg.storage_format,
            "sources": results,
        }
        _add_retention_policy(
            partial_manifest, cfg, partial_created, prev if reused_any else {}
        )
        _write_json_atomic(manifest_path, partial_manifest)

    total_utf8_mb = round(sum(r["utf8_bytes"] for r in results) / (1024 * 1024), 3)
    total_disk_mb = round(sum(r["compressed_bytes"] for r in results) / (1024 * 1024), 3)
    created_at = _manifest_created_at(prev if reused_any else {})
    manifest: dict[str, Any] = {
        "version": cfg.version,
        "created_at": created_at.isoformat(),
        "scale_factor": scale_factor,
        "storage_format": cfg.storage_format,
        "summary": {
            "total_sources": len(results),
            "total_docs": sum(r["written_docs"] for r in results),
            "total_utf8_mb": total_utf8_mb,
            "total_compressed_mb": total_disk_mb,
        },
        "sources": results,
    }
    _add_retention_policy(manifest, cfg, created_at, prev if reused_any else {})
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _manifest_created_at(prev: dict[str, Any]) -> datetime:
    """Fecha original del manifiesto previo o, si no hay, la actual."""
    recorded = prev.get("created_at")
    return datetime.fromisoformat(str(recorded)) if recorded else datetime.now(UTC)


def _add_retention_policy(
    manifest: dict[str, Any],
    cfg: DataPipelineConfig,
    created_at: datetime,
    prev: dict[str, Any],
) -> None:
    """Añade el bloque `retention_policy` de la Capa 1 si la config fija un plazo.

    Con shards reutilizados (`prev` no vacío) y el mismo plazo se copia la política
    anterior; si el plazo cambió, se recalcula desde la fecha original.
    """
    if cfg.raw_retention_days is None:
        return
    prev_policy = prev.get("retention_policy")
    if (
        isinstance(prev_policy, dict)
        and prev_policy.get("retention_days") == cfg.raw_retention_days
    ):
        manifest["retention_policy"] = dict(prev_policy)
        return
    manifest["retention_policy"] = {
        "retention_days": cfg.raw_retention_days,
        "expires_at": (created_at + timedelta(days=cfg.raw_retention_days)).isoformat(),
    }


def purge_expired_raw_shards(
    raw_dir: Path,
    *,
    now: datetime | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Borra los shards crudos de `raw_dir` cuyo plazo de retención haya vencido.

    Solo considera los archivos de datos listados en `sources` del manifiesto; nunca
    borra `raw_manifest.json`, que conserva la traza (`purged_at`, `purged_files`).
    Con `dry_run=True` (por defecto) solo informa de los candidatos.
    """
    manifest_path = raw_dir / _MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"No existe {manifest_path}")
    if now is None:
        now = datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("`now` debe incluir zona horaria (por ejemplo, UTC).")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy = manifest.get("retention_policy")
    report: dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "now": now.isoformat(),
        "dry_run": dry_run,
        "expired": False,
        "expires_at": None,
        "candidates": [],
        "purged_files": [],
    }
    if not isinstance(policy, dict):
        report["reason"] = "no_retention_policy"
        return report

    expires_at = datetime.fromisoformat(str(policy["expires_at"]))
    report["expires_at"] = expires_at.isoformat()
    if now < expires_at:
        report["reason"] = "not_expired"
        return report
    report["expired"] = True

    allowed_suffixes = tuple(_RAW_EXTENSIONS.values())
    candidates: list[str] = []
    for entry in manifest.get("sources", []):
        name = str(entry.get("file", ""))
        # Solo nombres simples de shards crudos dentro de `raw_dir`.
        if Path(name).name != name or name == _MANIFEST_NAME:
            continue
        if not name.endswith(allowed_suffixes):
            continue
        if (raw_dir / name).is_file():
            candidates.append(name)
    report["candidates"] = candidates

    if dry_run or not candidates:
        return report

    for name in candidates:
        (raw_dir / name).unlink()
        logger.info("Capa 1: shard crudo vencido eliminado: %s", name)

    policy["purged_at"] = now.isoformat()
    policy["purged_files"] = sorted(set(policy.get("purged_files", [])) | set(candidates))
    _write_json_atomic(manifest_path, manifest)
    report["purged_files"] = candidates
    return report
