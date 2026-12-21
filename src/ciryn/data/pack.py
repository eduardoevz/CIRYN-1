"""Procesamiento limpio/dedup/PII, descontaminación 13-gramas y empaquetado uint16 memmap."""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import logging
import random
import shutil
import time
import unicodedata
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ciryn._optional import import_data_extra
from ciryn.config.schema import DataPipelineConfig
from ciryn.data.cleaning import clean_and_split_document
from ciryn.data.dedup import DocumentDeduplicator, canonical_doc_hash
from ciryn.data.ingest import raw_shard_name
from ciryn.data.language import matches_language
from ciryn.data.pii import filter_and_mask_pii
from ciryn.tokenizer import CIRYNTokenizer

logger = logging.getLogger("ciryn.data.pack")

_SHARD_EXTENSIONS: dict[str, str] = {"jsonl_gz": ".jsonl.gz", "parquet": ".parquet"}
_PARQUET_BATCH_ROWS = 1024
_PARQUET_FEATURE = "El formato Parquet"


def _shard_ext(storage_format: str) -> str:
    try:
        return _SHARD_EXTENSIONS[storage_format]
    except KeyError:
        raise ValueError(f"storage_format desconocido: {storage_format!r}") from None


def _processed_path(processed_dir: Path, lang: str, storage_format: str) -> Path:
    return processed_dir / f"processed_{lang}{_shard_ext(storage_format)}"


def _iter_shard_rows(
    path: Path, *, columns: Sequence[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Itera las filas de un shard `.jsonl.gz` o `.parquet` en streaming.

    En Parquet la columna `doc_hash` se expone como `sha256`, igual que en `.jsonl.gz`.
    `columns` solo limita la lectura en Parquet; en `.jsonl.gz` se leen filas completas.
    """
    if path.name.endswith(".parquet"):
        pq = import_data_extra("pyarrow.parquet", feature=_PARQUET_FEATURE)
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(
            batch_size=_PARQUET_BATCH_ROWS,
            columns=list(columns) if columns is not None else None,
        ):
            for row in batch.to_pylist():
                if "doc_hash" in row:
                    row["sha256"] = row.pop("doc_hash")
                yield row
        return
    with gzip.open(path, mode="rt", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


class _ProcessedShardWriter:
    """Escribe documentos procesados en `.jsonl.gz` o en Parquet (zstd) por lotes."""

    def __init__(self, path: Path, storage_format: str) -> None:
        self._rows: list[dict[str, Any]] = []
        self._gz: Any = None
        self._writer: Any = None
        if storage_format == "parquet":
            pa = import_data_extra("pyarrow", feature=_PARQUET_FEATURE)
            pq = import_data_extra("pyarrow.parquet", feature=_PARQUET_FEATURE)
            self._pa = pa
            self._schema = pa.schema(
                [
                    pa.field("id", pa.string(), nullable=False),
                    pa.field("source", pa.string(), nullable=False),
                    pa.field("lang", pa.string(), nullable=False),
                    pa.field("doc_hash", pa.string(), nullable=False),
                    pa.field("bytes", pa.int64(), nullable=False),
                    pa.field("text", pa.string(), nullable=False),
                ]
            )
            self._writer = pq.ParquetWriter(str(path), self._schema, compression="zstd")
        else:
            _shard_ext(storage_format)
            self._gz = gzip.open(path, mode="wt", encoding="utf-8", compresslevel=1)

    def write(
        self, *, doc_id: str, source: str, lang: str, doc_hash: str, n_bytes: int, text: str
    ) -> None:
        if self._gz is not None:
            # Mismas claves y orden que `v1`: el hash del documento va en `sha256`.
            rec = {
                "id": doc_id,
                "source": source,
                "lang": lang,
                "sha256": doc_hash,
                "bytes": n_bytes,
                "text": text,
            }
            self._gz.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return
        self._rows.append(
            {
                "id": doc_id,
                "source": source,
                "lang": lang,
                "doc_hash": doc_hash,
                "bytes": n_bytes,
                "text": text,
            }
        )
        if len(self._rows) >= _PARQUET_BATCH_ROWS:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            batch = self._pa.RecordBatch.from_pylist(self._rows, schema=self._schema)
            self._writer.write_batch(batch)
            self._rows = []

    def close(self) -> None:
        if self._gz is not None:
            self._gz.close()
            return
        self._flush()
        self._writer.close()

    def __enter__(self) -> _ProcessedShardWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _detect_processed_format(processed_dir: Path, default: str) -> str:
    """Formato de `processed_dir` según su manifiesto (`v1` sin campo = `jsonl_gz`)."""
    manifest_path = processed_dir / "processed_manifest.json"
    if not manifest_path.exists():
        return default
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return str(manifest.get("storage_format", "jsonl_gz"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ngram_hash64(words: list[str], start: int, n: int) -> int:
    gram = " ".join(words[start : start + n]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little")


def _extract_ngram_hashes(text: str, *, n: int, stride: int) -> set[int]:
    words = text.lower().split()
    if len(words) < n:
        return set()
    return {_ngram_hash64(words, i, n) for i in range(0, len(words) - n + 1, stride)}


def _has_ngram_contamination(text: str, indexed_ngrams: set[int], *, n: int) -> bool:
    if not indexed_ngrams:
        return False
    words = text.lower().split()
    if len(words) < n:
        return False
    for i in range(len(words) - n + 1):
        if _ngram_hash64(words, i, n) in indexed_ngrams:
            return True
    return False


def _has_eval_contamination(
    text: str,
    base_ngrams: set[int],
    base_n: int,
    extra_ngrams_by_n: dict[int, set[int]],
) -> bool:
    """Comprueba los n-gramas de `val`/`test` y, si van aparte, los de textos externos."""
    if _has_ngram_contamination(text, base_ngrams, n=base_n):
        return True
    return any(
        _has_ngram_contamination(text, ngrams, n=n_size)
        for n_size, ngrams in extra_ngrams_by_n.items()
    )


def _verify_existing_processed(
    processed_dir: Path,
    *,
    samples_per_source: int = 5,
    expected_format: str | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]] | None:
    """Reutiliza `processed_manifest.json` si sus shards pasan SHA-256.

    El formato se lee del manifiesto (`v1` sin campo = `jsonl_gz`); si no coincide con
    `expected_format`, no se reutiliza.
    """
    manifest_path = processed_dir / "processed_manifest.json"
    if not manifest_path.exists():
        return None
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    storage_format = str(manifest.get("storage_format", "jsonl_gz"))
    if storage_format not in _SHARD_EXTENSIONS:
        return None
    if expected_format is not None and storage_format != expected_format:
        return None
    files = manifest.get("files", {})
    if not files:
        return None
    for lang in ("es", "en"):
        if _processed_path(processed_dir, lang, storage_format).name not in files:
            return None
    for name, info in files.items():
        path = processed_dir / name
        if not path.exists() or _sha256_file(path) != info.get("sha256"):
            return None

    # Reconstruir muestras de calidad por fuente en una pasada ligera
    samples: dict[str, list[str]] = {
        str(src["id"]): [] for src in manifest.get("sources", [])
    }
    for lang in ("es", "en"):
        proc_path = _processed_path(processed_dir, lang, storage_format)
        for row in _iter_shard_rows(proc_path, columns=("source", "text")):
            src_id = str(row["source"])
            if src_id in samples and len(samples[src_id]) < samples_per_source:
                samples[src_id].append(str(row["text"])[:500])
            if all(len(v) >= samples_per_source for v in samples.values()):
                break
    return manifest, samples


def process_raw_to_clean(
    cfg: DataPipelineConfig,
    raw_dir: Path,
    processed_dir: Path,
    *,
    scale_factor: float = 1.0,
    samples_per_source: int = 5,
    reuse_existing: bool = False,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Limpia, filtra idioma, enmascara PII y deduplica por idioma hacia `processed_dir`."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    if reuse_existing:
        cached = _verify_existing_processed(
            processed_dir,
            samples_per_source=samples_per_source,
            expected_format=cfg.storage_format,
        )
        if cached is not None:
            logger.info("Reutilizando corpus procesado verificado SHA-256 en %s", processed_dir)
            return cached
    source_stats: list[dict[str, Any]] = []
    quality_samples: dict[str, list[str]] = {}
    files_meta: dict[str, dict[str, Any]] = {}
    dedup_summary: dict[str, dict[str, int]] = {}

    for lang in ("es", "en"):
        lang_sources = [s for s in cfg.sources if s.language == lang]
        dedup = DocumentDeduplicator(cfg.dedup)
        out_path = _processed_path(processed_dir, lang, cfg.storage_format)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        doc_seq = 0
        with _ProcessedShardWriter(tmp_path, cfg.storage_format) as out_fh:
            for src in lang_sources:
                raw_path = raw_dir / raw_shard_name(src.id, cfg.storage_format)
                if not raw_path.exists():
                    raise FileNotFoundError(f"Falta shard crudo requerido: {raw_path}")

                target_bytes = int(max(0.20, src.clean_target_mb * scale_factor) * 1024 * 1024)
                kept_bytes = 0
                kept_docs = 0
                raw_docs = 0
                rej_quality: dict[str, int] = {}
                rej_lang = 0
                rej_pii = 0
                rej_exact_dup = 0
                rej_near_dup = 0
                pii_masked_totals = {"email": 0, "ip": 0, "card": 0, "phone": 0}
                samples: list[str] = []

                t0 = time.perf_counter()
                for row in _iter_shard_rows(raw_path):
                    if kept_bytes >= target_bytes:
                        break
                    raw_docs += 1
                    raw_text = str(row.get("text", ""))

                    chunks, rej_reason = clean_and_split_document(raw_text, cfg.quality)
                    if not chunks:
                        key = rej_reason or "unknown"
                        rej_quality[key] = rej_quality.get(key, 0) + 1
                        continue

                    for chunk in chunks:
                        if kept_bytes >= target_bytes:
                            break
                        if not matches_language(
                            chunk,
                            lang,
                            snippet_chars=cfg.quality.lang_snippet_chars,
                            threshold=cfg.quality.lang_confidence_threshold,
                        ):
                            rej_lang += 1
                            continue

                        masked, pii_counts = filter_and_mask_pii(
                            chunk,
                            max_matches=cfg.quality.max_pii_matches_per_doc,
                            policy=src.pii_policy,
                        )
                        if masked is None:
                            rej_pii += 1
                            continue

                        doc_id = f"{lang}_{doc_seq}"
                        is_dup, dup_kind = dedup.is_duplicate_and_add(doc_id, masked)
                        if is_dup:
                            if dup_kind == "exact_dup":
                                rej_exact_dup += 1
                            else:
                                rej_near_dup += 1
                            continue

                        for k, v in pii_counts.items():
                            pii_masked_totals[k] += v

                        doc_hash = canonical_doc_hash(masked)
                        doc_bytes = len(masked.encode("utf-8"))
                        out_fh.write(
                            doc_id=doc_id,
                            source=src.id,
                            lang=lang,
                            doc_hash=doc_hash,
                            n_bytes=doc_bytes,
                            text=masked,
                        )
                        kept_bytes += doc_bytes
                        kept_docs += 1
                        doc_seq += 1
                        if len(samples) < samples_per_source:
                            samples.append(masked[:500])

                elapsed_s = round(time.perf_counter() - t0, 2)
                quality_samples[src.id] = samples
                source_stats.append(
                    {
                        "id": src.id,
                        "language": lang,
                        "license": src.license,
                        "raw_docs_read": raw_docs,
                        "kept_docs": kept_docs,
                        "kept_bytes": kept_bytes,
                        "kept_mb": round(kept_bytes / (1024 * 1024), 3),
                        "rejected_quality": rej_quality,
                        "rejected_lang": rej_lang,
                        "rejected_pii": rej_pii,
                        "rejected_exact_dup": rej_exact_dup,
                        "rejected_near_dup": rej_near_dup,
                        "pii_masked_counts": pii_masked_totals,
                        "elapsed_seconds": elapsed_s,
                    }
                )
                logger.info(
                    "Procesado %s (%s): kept=%d docs (%.2f MB), rej_lang=%d, "
                    "rej_dup=%d+%d, rej_pii=%d en %.1fs",
                    src.id,
                    lang,
                    kept_docs,
                    kept_bytes / (1024 * 1024),
                    rej_lang,
                    rej_exact_dup,
                    rej_near_dup,
                    rej_pii,
                    elapsed_s,
                )

        tmp_path.replace(out_path)
        files_meta[out_path.name] = {
            "compressed_bytes": out_path.stat().st_size,
            "sha256": _sha256_file(out_path),
        }
        lang_stats = [st for st in source_stats if st["language"] == lang]
        dedup_summary[lang] = {
            "rejected_exact_dup": sum(st["rejected_exact_dup"] for st in lang_stats),
            "rejected_near_dup": sum(st["rejected_near_dup"] for st in lang_stats),
            "lsh_false_positives_avoided": dedup.lsh_false_positives_avoided,
        }
        del dedup
        gc.collect()

    es_bytes = sum(s["kept_bytes"] for s in source_stats if s["language"] == "es")
    en_bytes = sum(s["kept_bytes"] for s in source_stats if s["language"] == "en")
    total_bytes = es_bytes + en_bytes

    manifest: dict[str, Any] = {
        "version": cfg.version,
        "created_at": datetime.now(UTC).isoformat(),
        "scale_factor": scale_factor,
        "storage_format": cfg.storage_format,
        "summary": {
            "total_kept_docs": sum(s["kept_docs"] for s in source_stats),
            "es_mb": round(es_bytes / (1024 * 1024), 3),
            "en_mb": round(en_bytes / (1024 * 1024), 3),
            "total_mb": round(total_bytes / (1024 * 1024), 3),
            "es_share_pct": round(100.0 * es_bytes / total_bytes, 2) if total_bytes else 0.0,
            "en_share_pct": round(100.0 * en_bytes / total_bytes, 2) if total_bytes else 0.0,
        },
        "dedup_summary": {
            "verify_similarity": cfg.dedup.verify_similarity,
            **dedup_summary,
            "total": {
                key: sum(dedup_summary[lang][key] for lang in ("es", "en"))
                for key in (
                    "rejected_exact_dup",
                    "rejected_near_dup",
                    "lsh_false_positives_avoided",
                )
            },
        },
        "sources": source_stats,
        "files": files_meta,
    }
    manifest_path = processed_dir / "processed_manifest.json"
    tmp_m = processed_dir / "processed_manifest.json.tmp"
    tmp_m.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    tmp_m.replace(manifest_path)
    return manifest, quality_samples


def _write_tokens_batch(
    tokenizer: CIRYNTokenizer,
    texts: list[str],
    out_fh: Any,
) -> tuple[int, int]:
    """Tokeniza un lote con `<|eos|>`, valida `uint16` y escribe bytes al archivo binario."""
    encoded = tokenizer.encode_batch(texts, add_bos=False, add_eos=True)
    flat: list[int] = []
    eos_count = 0
    eos_id = tokenizer.eos_id
    for seq in encoded:
        if seq and seq[-1] == eos_id:
            eos_count += 1
        flat.extend(seq)
    if not flat:
        return 0, 0
    max_id = max(flat)
    min_id = min(flat)
    if min_id < 0 or max_id > 65535:
        raise ValueError(f"Token IDs fuera de rango uint16: min={min_id}, max={max_id}")
    arr = np.asarray(flat, dtype=np.uint16)
    out_fh.write(arr.tobytes())
    return len(flat), eos_count


def _verify_memmap_split(
    bin_path: Path,
    expected_tokens: int,
    tokenizer: CIRYNTokenizer,
) -> dict[str, Any]:
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    if len(mm) != expected_tokens:
        raise RuntimeError(
            f"Desajuste de tokens en {bin_path.name}: esperado {expected_tokens}, real {len(mm)}"
        )
    max_val = int(mm.max()) if len(mm) > 0 else 0
    if max_val >= tokenizer.vocab_size:
        raise RuntimeError(
            f"ID inválido {max_val} >= vocab_size ({tokenizer.vocab_size}) en {bin_path.name}"
        )
    sample_len = min(64, len(mm))
    preview = tokenizer.decode([int(x) for x in mm[:sample_len]]) if sample_len > 0 else ""
    del mm
    return {
        "tokens": expected_tokens,
        "bytes_on_disk": bin_path.stat().st_size,
        "max_token_id": max_val,
        "sha256": _sha256_file(bin_path),
        "decode_preview": preview[:160],
    }


def pack_tokenized_dataset(
    cfg: DataPipelineConfig,
    processed_dir: Path,
    tokenized_dir: Path,
    tokenizer: CIRYNTokenizer,
    *,
    seed: int = 42,
    val_tokens_per_lang: int | None = None,
    test_tokens_per_lang: int | None = None,
    extra_eval_texts: Sequence[str] | None = None,
    extra_eval_ngram_size: int | Sequence[int] | None = None,
    extra_eval_stride: int | Sequence[int] = 1,
) -> dict[str, Any]:
    """Separa train/val/test, descontamina 13-gramas, baraja train y empaqueta `np.uint16`.

    `extra_eval_texts` son textos de evaluación externos al corpus (p. ej. la suite ciega
    `CIRYN-Eval-Blind-v1`): se indexan por hash canónico y por todos sus 13-gramas
    (`extra_eval_stride=1`) para descartar de `train` cualquier documento que los contenga.
    Con `None` el resultado es idéntico al de `v1`.

    `extra_eval_ngram_size` fija el tamaño de n-grama (`>= 5`) solo para esos textos
    externos (un entero para todos o uno por texto), de modo que una pregunta ciega más
    corta que 13 palabras se detecte sin bajar el tamaño de n-grama de los `.bin` largos;
    los 13-gramas de `val`/`test` no cambian. Con `None` se usa `decontam_ngram_size`.

    `extra_eval_stride` (`>= 1`) es el paso entre n-gramas indexados de esos textos: un
    entero para todos o uno por texto. Un paso mayor acota la RAM con documentos largos
    (los `.bin` de `v1`), pero deja huecos: los textos cortos deben ir siempre con `1`.
    """
    base_n = cfg.dedup.decontam_ngram_size
    extra_texts = list(extra_eval_texts) if extra_eval_texts is not None else []
    if extra_eval_ngram_size is None:
        extra_ngram_sizes = [base_n] * len(extra_texts)
    elif isinstance(extra_eval_ngram_size, bool) or isinstance(extra_eval_ngram_size, int):
        if isinstance(extra_eval_ngram_size, bool) or extra_eval_ngram_size < 5:
            raise ValueError(
                f"extra_eval_ngram_size debe ser un entero >= 5, recibido {extra_eval_ngram_size!r}"
            )
        extra_ngram_sizes = [extra_eval_ngram_size] * len(extra_texts)
    elif isinstance(extra_eval_ngram_size, Sequence) and not isinstance(
        extra_eval_ngram_size, str | bytes
    ):
        extra_ngram_sizes = list(extra_eval_ngram_size)
        if len(extra_ngram_sizes) != len(extra_texts):
            raise ValueError(
                f"extra_eval_ngram_size tiene {len(extra_ngram_sizes)} valores para "
                f"{len(extra_texts)} textos externos"
            )
        for n_val in extra_ngram_sizes:
            if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val < 5:
                raise ValueError(
                    f"extra_eval_ngram_size debe ser un entero >= 5, recibido {n_val!r}"
                )
    else:
        raise ValueError(
            f"extra_eval_ngram_size debe ser un entero >= 5, recibido {extra_eval_ngram_size!r}"
        )
    extra_strides = (
        [extra_eval_stride] * len(extra_texts)
        if isinstance(extra_eval_stride, int)
        else list(extra_eval_stride)
    )
    if len(extra_strides) != len(extra_texts):
        raise ValueError(
            f"extra_eval_stride tiene {len(extra_strides)} valores para "
            f"{len(extra_texts)} textos externos"
        )
    if extra_eval_stride == 0 or any(s < 1 for s in extra_strides):
        raise ValueError("extra_eval_stride debe ser >= 1")
    tokenized_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    val_target = (
        val_tokens_per_lang if val_tokens_per_lang is not None else cfg.val_tokens_per_lang
    )
    test_target = (
        test_tokens_per_lang if test_tokens_per_lang is not None else cfg.test_tokens_per_lang
    )

    # 1. Asignación determinista estratificada a val/test/train en un solo paso por idioma
    eval_hashes: set[str] = set()
    eval_ngrams: set[int] = set()
    split_stats: dict[str, dict[str, Any]] = {}

    # Textos externos de evaluación: se indexan antes de filtrar `train`, con el mismo
    # NFC que aplica la limpieza y, por defecto, con stride 1 para no dejar huecos.
    # Si su tamaño de n-grama difiere del de `val`/`test`, van en índices aparte por tamaño.
    extra_eval_ngrams_count = 0
    extra_only_ngrams: dict[int, set[int]] = {}
    if extra_eval_texts is not None:
        extra_ngrams_by_n: dict[int, set[int]] = {}
        for extra_text, n_size, stride in zip(
            extra_texts, extra_ngram_sizes, extra_strides, strict=True
        ):
            normalized = unicodedata.normalize("NFC", str(extra_text))
            if not normalized.strip():
                continue
            eval_hashes.add(canonical_doc_hash(normalized))
            extra_ngrams_by_n.setdefault(n_size, set()).update(
                _extract_ngram_hashes(normalized, n=n_size, stride=stride)
            )
        extra_eval_ngrams_count = sum(len(s) for s in extra_ngrams_by_n.values())
        if base_n in extra_ngrams_by_n:
            eval_ngrams.update(extra_ngrams_by_n.pop(base_n))
        extra_only_ngrams = extra_ngrams_by_n

    tmp_buckets_dir = tokenized_dir / "_tmp_train_buckets"
    if tmp_buckets_dir.exists():
        shutil.rmtree(tmp_buckets_dir)
    tmp_buckets_dir.mkdir(parents=True, exist_ok=True)

    bucket_paths = [
        tmp_buckets_dir / f"bucket_{i:02d}.jsonl" for i in range(cfg.shuffle_buckets)
    ]
    storage_format = _detect_processed_format(processed_dir, cfg.storage_format)

    # Contar documentos totales por idioma para calcular probabilidad de reserva estratificada
    lang_doc_counts: dict[str, int] = {}
    lang_byte_totals: dict[str, int] = {}
    for lang in ("es", "en"):
        proc_path = _processed_path(processed_dir, lang, storage_format)
        cnt = 0
        b_tot = 0
        for row in _iter_shard_rows(proc_path, columns=("bytes",)):
            cnt += 1
            b_tot += int(row["bytes"])
        lang_doc_counts[lang] = cnt
        lang_byte_totals[lang] = b_tot

    train_candidates_es = 0
    train_candidates_en = 0
    decontam_exact_dropped = 0
    decontam_ngram_dropped = 0

    try:
        # Paso A: Extraer val_<lang> y test_<lang> estratificados y escribir sus binarios uint16
        eval_split_doc_ids: set[str] = set()
        for lang in ("es", "en"):
            proc_path = _processed_path(processed_dir, lang, storage_format)
            bytes_per_tok = 4.09 if lang == "es" else 3.92
            est_total_tokens = max(1.0, lang_byte_totals[lang] / bytes_per_tok)
            # Limitar val/test a máximo 10% cada uno para corridas mini
            eff_val = min(val_target, int(est_total_tokens * 0.10))
            eff_test = min(test_target, int(est_total_tokens * 0.10))
            eval_prob = min(0.45, ((eff_val + eff_test) * 1.35) / est_total_tokens)

            val_tmp = tokenized_dir / f"val_{lang}.bin.tmp"
            test_tmp = tokenized_dir / f"test_{lang}.bin.tmp"
            val_toks = 0
            test_toks = 0
            val_docs = 0
            test_docs = 0
            val_eos = 0
            test_eos = 0

            val_buf: list[str] = []
            test_buf: list[str] = []

            with (
                val_tmp.open("wb") as val_fh,
                test_tmp.open("wb") as test_fh,
            ):
                for row in _iter_shard_rows(proc_path):
                    if val_toks >= eff_val and test_toks >= eff_test:
                        break
                    # Muestreo uniforme determinista a lo largo de todas las fuentes del idioma
                    if rng.random() > eval_prob:
                        continue
                    text = str(row["text"])
                    doc_id = str(row["id"])
                    doc_hash = str(row["sha256"])

                    assign_val = val_toks < eff_val and (
                        test_toks >= eff_test or rng.random() < 0.5
                    )
                    eval_split_doc_ids.add(doc_id)
                    eval_hashes.add(doc_hash)
                    eval_ngrams.update(
                        _extract_ngram_hashes(
                            text,
                            n=cfg.dedup.decontam_ngram_size,
                            stride=cfg.dedup.decontam_index_stride,
                        )
                    )
                    if assign_val:
                        val_buf.append(text)
                        val_docs += 1
                        if len(val_buf) >= 128:
                            nt, ne = _write_tokens_batch(tokenizer, val_buf, val_fh)
                            val_toks += nt
                            val_eos += ne
                            val_buf.clear()
                    else:
                        test_buf.append(text)
                        test_docs += 1
                        if len(test_buf) >= 128:
                            nt, ne = _write_tokens_batch(tokenizer, test_buf, test_fh)
                            test_toks += nt
                            test_eos += ne
                            test_buf.clear()

                if val_buf:
                    nt, ne = _write_tokens_batch(tokenizer, val_buf, val_fh)
                    val_toks += nt
                    val_eos += ne
                if test_buf:
                    nt, ne = _write_tokens_batch(tokenizer, test_buf, test_fh)
                    test_toks += nt
                    test_eos += ne

            val_bin = tokenized_dir / f"val_{lang}.bin"
            test_bin = tokenized_dir / f"test_{lang}.bin"
            val_tmp.replace(val_bin)
            test_tmp.replace(test_bin)

            split_stats[f"val_{lang}"] = {
                "docs": val_docs,
                "eos_tokens": val_eos,
                **_verify_memmap_split(val_bin, val_toks, tokenizer),
            }
            split_stats[f"test_{lang}"] = {
                "docs": test_docs,
                "eos_tokens": test_eos,
                **_verify_memmap_split(test_bin, test_toks, tokenizer),
            }
            logger.info(
                "Splits eval %s listos: val=%d tok (%d docs), test=%d tok (%d docs)",
                lang,
                val_toks,
                val_docs,
                test_toks,
                test_docs,
            )

        # Paso B: Descontaminar train contra eval (SHA-256 + 13-gramas) y distribuir en buckets
        bucket_fhs = [p.open("w", encoding="utf-8", newline="\n") for p in bucket_paths]
        train_es_tokens_est_bytes = 0
        train_en_tokens_est_bytes = 0
        try:
            for lang in ("es", "en"):
                proc_path = _processed_path(processed_dir, lang, storage_format)
                for row in _iter_shard_rows(proc_path):
                    if str(row["id"]) in eval_split_doc_ids:
                        continue
                    doc_hash = str(row["sha256"])
                    if doc_hash in eval_hashes:
                        decontam_exact_dropped += 1
                        continue
                    text = str(row["text"])
                    if _has_eval_contamination(
                        text, eval_ngrams, base_n, extra_only_ngrams
                    ):
                        decontam_ngram_dropped += 1
                        continue

                    b_idx = rng.randrange(cfg.shuffle_buckets)
                    bucket_fhs[b_idx].write(
                        json.dumps({"lang": lang, "text": text}, ensure_ascii=False) + "\n"
                    )
                    if lang == "es":
                        train_candidates_es += 1
                        train_es_tokens_est_bytes += int(row["bytes"])
                    else:
                        train_candidates_en += 1
                        train_en_tokens_est_bytes += int(row["bytes"])
        finally:
            for fh in bucket_fhs:
                fh.close()

        indexed_ngrams_count = len(eval_ngrams) + sum(
            len(s) for s in extra_only_ngrams.values()
        )

        # Paso C: Barajar cada bucket individualmente y empaquetar train.bin en np.uint16,
        # volviendo a comprobar cada documento escrito contra el índice de descontaminación.
        verified_remaining_overlap = 0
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
                for rec in records:
                    rec_text = str(rec["text"])
                    if canonical_doc_hash(rec_text) in eval_hashes or _has_eval_contamination(
                        rec_text, eval_ngrams, base_n, extra_only_ngrams
                    ):
                        verified_remaining_overlap += 1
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
                        arr = np.asarray(flat, dtype=np.uint16)
                        train_fh.write(arr.tobytes())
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
                    arr = np.asarray(flat, dtype=np.uint16)
                    train_fh.write(arr.tobytes())
                    train_toks += len(flat)

        # Liberar índices de descontaminación una vez verificado train
        del eval_ngrams
        del extra_only_ngrams
        del eval_hashes
        gc.collect()
        if verified_remaining_overlap:
            train_tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Descontaminación incompleta: {verified_remaining_overlap} documentos de "
                "train siguen solapando con textos de evaluación"
            )

        train_bin = tokenized_dir / "train.bin"
        train_tmp.replace(train_bin)
        split_stats["train"] = {
            "docs": train_candidates_es + train_candidates_en,
            "docs_es": train_candidates_es,
            "docs_en": train_candidates_en,
            "tokens_es": train_es_toks,
            "tokens_en": train_en_toks,
            "es_token_share_pct": (
                round(100.0 * train_es_toks / train_toks, 2) if train_toks else 0.0
            ),
            "en_token_share_pct": (
                round(100.0 * train_en_toks / train_toks, 2) if train_toks else 0.0
            ),
            "eos_tokens": train_eos,
            **_verify_memmap_split(train_bin, train_toks, tokenizer),
        }
    finally:
        if tmp_buckets_dir.exists():
            shutil.rmtree(tmp_buckets_dir)

    total_all_tokens = sum(int(s["tokens"]) for s in split_stats.values())
    meta: dict[str, Any] = {
        "version": cfg.version,
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "dtype": "uint16",
        "tokenizer": {
            "name": tokenizer.metadata.get("name", "CIRYN-Tok-v1"),
            "version": tokenizer.metadata.get("version", "1.0.0"),
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
            "tokenizer_dir": str(cfg.tokenizer_dir),
        },
        "anti_contamination": {
            "decontam_ngram_size": cfg.dedup.decontam_ngram_size,
            "decontam_index_stride": cfg.dedup.decontam_index_stride,
            "indexed_eval_ngrams": indexed_ngrams_count,
            "dropped_train_exact_overlap": decontam_exact_dropped,
            "dropped_train_ngram_overlap": decontam_ngram_dropped,
            "verified_remaining_overlap": verified_remaining_overlap,
        },
        "total_tokens_all_splits": total_all_tokens,
        "splits": split_stats,
    }
    if extra_eval_texts is not None:
        # Solo se añaden con textos externos, para que `meta.json` de `v1` no cambie.
        unique_ns = sorted(set(extra_ngram_sizes))
        recorded_n: int | list[int] = (
            unique_ns[0] if len(unique_ns) == 1 else (unique_ns or base_n)
        )
        meta["anti_contamination"]["extra_eval_texts_count"] = len(extra_eval_texts)
        meta["anti_contamination"]["extra_eval_indexed_ngrams"] = extra_eval_ngrams_count
        meta["anti_contamination"]["extra_eval_ngram_size"] = recorded_n
        meta["anti_contamination"]["extra_eval_strides"] = sorted(set(extra_strides))
    meta_path = tokenized_dir / "meta.json"
    tmp_meta = tokenized_dir / "meta.json.tmp"
    tmp_meta.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    tmp_meta.replace(meta_path)
    return meta
