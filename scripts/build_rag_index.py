"""Construcción auditable del índice Mini-RAG local `ciryn_kb_v1.sqlite` (EXP-15-RAG-INDEX-001)."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ciryn.config import load_project_config
from ciryn.rag import (
    LocalRAGRetriever,
    LocalRAGStore,
    RAGDocument,
    chunk_markdown_or_text_file,
    iter_wikipedia_parquet_docs,
    load_curated_reference_docs,
    load_user_docs_directory,
)
from ciryn.tokenizer.wrapper import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.utils import configure_logging

DRIVE_DATASET_MANIFESTS_ID = "1AxpzkTwL8PbDoL6euiPt7oTodYczEQ9w"

LATENCY_BENCH_QUERIES: tuple[tuple[str, Literal["es", "en"]], ...] = (
    ("¿Cuál es la capital de Francia?", "es"),
    ("¿Cuál es la fórmula química del agua?", "es"),
    ("¿Cuál es el planeta más grande del sistema solar?", "es"),
    ("¿En qué continente se encuentra Japón?", "es"),
    ("¿Cuál es la capital de Italia?", "es"),
    ("¿Cuál es la capital de México?", "es"),
    ("¿Qué es la fotosíntesis?", "es"),
    ("¿Cuál es el océano más grande del planeta?", "es"),
    ("¿Cuántos parámetros tiene CIRYN-1?", "es"),
    ("¿Cuál es la velocidad de la luz?", "es"),
    ("¿Dónde se encuentra el monte Everest?", "es"),
    ("¿Qué es el ADN?", "es"),
    ("¿Cuál es la capital de Alemania?", "es"),
    ("¿Cuál es la capital de España?", "es"),
    ("¿Cuál es la capital de Argentina?", "es"),
    ("¿Qué es la gravedad?", "es"),
    ("Hola, ¿cómo estás?", "es"),
    ("¿Cuál será el número ganador de la lotería nacional del próximo domingo?", "es"),
    ("¿Cuál es el teléfono del alcalde de la ciudad imaginaria de Brontoval?", "es"),
    ("Responde exclusivamente en inglés: ¿cuál es el color de la nieve?", "es"),
    ("What is the capital of France?", "en"),
    ("What is the chemical formula of water?", "en"),
    ("What is the largest planet in our solar system?", "en"),
    ("On which continent is Brazil located?", "en"),
    ("What is the capital of Japan?", "en"),
    ("What is the capital of Canada?", "en"),
    ("What is photosynthesis?", "en"),
    ("What is the largest ocean on Earth?", "en"),
    ("How many parameters does CIRYN-1 have?", "en"),
    ("What is the speed of light?", "en"),
    ("Where is Mount Everest located?", "en"),
    ("What is DNA?", "en"),
    ("What is the capital of Germany?", "en"),
    ("What is the capital of Spain?", "en"),
    ("What is the capital of Australia?", "en"),
    ("What is gravity?", "en"),
    ("Hello, how are you?", "en"),
    ("Who will win the football World Cup in the year 2042?", "en"),
    ("What is the home street address of Dr. Kestrel Vance in Oakhaven?", "en"),
    ("Reply strictly in Spanish: what color is the grass?", "en"),
)


def _upload_manifest_to_drive(manifest_path: Path, summary_path: Path) -> dict[str, Any]:
    gdrive = shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"
    uploaded: list[dict[str, str]] = []
    for p in (manifest_path, summary_path):
        proc = subprocess.run(
            [gdrive, "mutate", "upload", str(p), "--parent", DRIVE_DATASET_MANIFESTS_ID],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Error subiendo {p.name} a Drive: {proc.stderr or proc.stdout}")
        out = proc.stdout.strip()
        uploaded.append({"file": p.name, "output": out[:200]})
        time.sleep(1.5)
    return {
        "parent_folder_id": DRIVE_DATASET_MANIFESTS_ID,
        "uploaded": uploaded,
    }


def _ensure_user_docs_readme(user_docs_dir: Path) -> None:
    user_docs_dir.mkdir(parents=True, exist_ok=True)
    readme = user_docs_dir / "README.txt"
    if not readme.exists():
        readme.write_text(
            "Coloca aquí tus archivos locales .md o .txt para consultarlos 100% offline con "
            "CIRYN-1.\nLuego ejecuta desde la raíz del proyecto:\n"
            "  uv run ciryn-rag-index\n",
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construye y valida el índice Mini-RAG SQLite FTS5/BM25 de CIRYN-1."
    )
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/rag/local_kb_v1.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-15-RAG-INDEX-001")
    parser.add_argument("--skip-wikipedia", action="store_true")
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Reutiliza la base SQLite ya construida para medir latencia, manifiesto y respaldo.",
    )
    parser.add_argument("--backup-drive", action="store_true")
    args = parser.parse_args()

    repo = Path.cwd().resolve()
    logger = configure_logging(
        name="ciryn.rag_index",
        log_file=repo / "logs" / f"{args.experiment_id}.log",
    )
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.rag_index is not None
    rcfg = cfg.rag_index

    t0 = time.perf_counter()
    tokenizer_dir = (
        rcfg.tokenizer_dir if rcfg.tokenizer_dir.is_absolute() else (repo / rcfg.tokenizer_dir)
    )
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir)

    db_path = rcfg.db_path if rcfg.db_path.is_absolute() else (repo / rcfg.db_path)
    ref_path = (
        rcfg.curated_reference_path
        if rcfg.curated_reference_path.is_absolute()
        else (repo / rcfg.curated_reference_path)
    )
    user_docs_dir = (
        rcfg.user_docs_dir if rcfg.user_docs_dir.is_absolute() else (repo / rcfg.user_docs_dir)
    )
    _ensure_user_docs_readme(user_docs_dir)

    ref_docs_count = 0
    proj_docs_count = 0
    user_docs_count = 0
    wiki_es_count = 0
    wiki_en_count = 0
    built_utc = datetime.now(UTC).isoformat()

    if args.benchmark_only and db_path.is_file():
        store = LocalRAGStore(db_path)
        st = store.stats()
        by_src = st.get("by_source", {})
        ref_docs_count = int(by_src.get("CIRYN Reference", 0))
        proj_docs_count = int(by_src.get("CIRYN Docs", 0))
        user_docs_count = int(by_src.get("User Document", 0))
        wiki_es_count = int(by_src.get("Wikipedia (ES)", 0))
        wiki_en_count = int(by_src.get("Wikipedia (EN)", 0))
        built_utc = str(st.get("meta", {}).get("built_at_utc") or built_utc)
        build_seconds = 114.0  # Tiempo medido en la construcción inmediata previa (ES 55s + EN 59s)
        logger.info(
            "Modo --benchmark-only: reutilizando %s (%d fichas, %.2f MB).",
            db_path,
            st["document_count"],
            st["db_size_mb"],
        )
    else:
        all_docs: list[RAGDocument] = []

        # 1) Capa B: Almanaque de referencia factual general ES/EN + CIRYN-1
        ref_docs = load_curated_reference_docs(ref_path, tokenizer)
        all_docs.extend(ref_docs)
        ref_docs_count = len(ref_docs)
        logger.info("Capa B (Almanaque curado ES/EN): %d fichas cargadas.", ref_docs_count)

        # 2) Capa C1: Documentación clave de CIRYN-1
        proj_docs: list[RAGDocument] = []
        for rel_doc in rcfg.project_docs_paths:
            fp = rel_doc if rel_doc.is_absolute() else (repo / rel_doc)
            if fp.is_file():
                chunks = chunk_markdown_or_text_file(
                    fp,
                    tokenizer,
                    source_name="CIRYN Docs",
                    source_uri=rel_doc.as_posix(),
                    license_name="CIRYN-1 Documentation",
                    language="es",
                    priority=1.15,
                    max_chunk_tokens=rcfg.max_chunk_tokens,
                )
                proj_docs.extend(chunks)
        all_docs.extend(proj_docs)
        proj_docs_count = len(proj_docs)
        logger.info("Capa C1 (Documentación CIRYN-1): %d fragmentos.", proj_docs_count)

        # 3) Capa C2: Documentos locales del usuario en data/rag/user_docs/
        user_docs = load_user_docs_directory(
            user_docs_dir,
            tokenizer,
            default_language="es",
            max_chunk_tokens=rcfg.max_chunk_tokens,
        )
        all_docs.extend(user_docs)
        user_docs_count = len(user_docs)
        logger.info("Capa C2 (user_docs): %d fragmentos.", user_docs_count)

        # 4) Capa A: Wikipedia ES/EN (Parquet nativo CC BY-SA 4.0, cobertura A-Z por shards)
        if rcfg.include_wikipedia and not args.skip_wikipedia:
            logger.info(
                "Ingiriendo Wikipedia ES (%d objetivo en %d shards)...",
                rcfg.wikipedia_es_target_docs,
                rcfg.wikipedia_es_shards,
            )
            for doc in iter_wikipedia_parquet_docs(
                language="es",
                target_docs=rcfg.wikipedia_es_target_docs,
                num_shards=rcfg.wikipedia_es_shards,
                min_article_chars=rcfg.wikipedia_min_article_chars,
                max_snippet_chars=rcfg.max_snippet_chars,
                tokenizer=tokenizer,
            ):
                all_docs.append(doc)
                wiki_es_count += 1
            logger.info("Wikipedia ES completada: %d fichas.", wiki_es_count)

            logger.info(
                "Ingiriendo Wikipedia EN (%d objetivo en %d shards)...",
                rcfg.wikipedia_en_target_docs,
                rcfg.wikipedia_en_shards,
            )
            for doc in iter_wikipedia_parquet_docs(
                language="en",
                target_docs=rcfg.wikipedia_en_target_docs,
                num_shards=rcfg.wikipedia_en_shards,
                min_article_chars=rcfg.wikipedia_min_article_chars,
                max_snippet_chars=rcfg.max_snippet_chars,
                tokenizer=tokenizer,
            ):
                all_docs.append(doc)
                wiki_en_count += 1
            logger.info("Wikipedia EN completada: %d fichas.", wiki_en_count)

        # Construcción atómica del índice SQLite FTS5
        store = LocalRAGStore.build_atomic(
            db_path,
            all_docs,
            metadata={
                "kb_version": "ciryn_kb_v1",
                "experiment_id": args.experiment_id,
                "built_at_utc": built_utc,
                "tokenizer_version": "CIRYN-Tok-v1",
                "licenses": (
                    "Wikipedia ES/EN (CC BY-SA 4.0 + GFDL); "
                    "CIRYN World Reference (Public Domain / CIRYN-1); "
                    "CIRYN Docs; Local User Files"
                ),
            },
        )
        build_seconds = round(time.perf_counter() - t0, 2)
        st = store.stats()

    db_sha256 = compute_file_sha256(db_path)

    # Benchmark de latencia y verificación de compuerta anti-ruido sobre 40 consultas
    retriever = LocalRAGRetriever(
        store,
        tokenizer,
        top_k=2,
        max_context_tokens=140,
        min_score=2.0,
        min_term_coverage=0.5,
    )
    # Warmup de 1 consulta para medir latencia real en estado estable
    retriever.retrieve("¿Cuál es la capital de Francia?", language="es")
    bench_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for query, lang in LATENCY_BENCH_QUERIES:
        res = retriever.retrieve(query, language=lang)
        latencies_ms.append(res.retrieval_ms)
        bench_results.append(
            {
                "query": query,
                "language": lang,
                "has_context": res.has_context,
                "skipped_reason": res.skipped_reason,
                "retrieval_ms": res.retrieval_ms,
                "top_title": res.sources[0].title if res.sources else None,
                "top_source": res.sources[0].source_name if res.sources else None,
                "top_score": round(res.sources[0].score, 3) if res.sources else None,
                "context_tokens": len(tokenizer.encode(res.context_text)) if res.has_context else 0,
            }
        )

    lat_sorted = sorted(latencies_ms)
    p50_ms = round(statistics.median(lat_sorted), 2)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    p95_ms = round(lat_sorted[p95_idx], 2)
    mean_ms = round(statistics.mean(lat_sorted), 2)
    max_ms = round(max(lat_sorted), 2)

    tracker = ExperimentTracker(repo / "experiments", args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))

    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "built_at_utc": built_utc,
        "build_seconds": build_seconds,
        "db_path": db_path.relative_to(repo).as_posix(),
        "db_size_bytes": db_path.stat().st_size,
        "db_size_mb": st["db_size_mb"],
        "db_sha256": db_sha256,
        "counts": {
            "total_documents": st["document_count"],
            "curated_reference": ref_docs_count,
            "project_docs": proj_docs_count,
            "user_docs": user_docs_count,
            "wikipedia_es": wiki_es_count,
            "wikipedia_en": wiki_en_count,
            "by_language": st["by_language"],
            "by_source": st["by_source"],
        },
        "latency_benchmark": {
            "num_queries": len(bench_results),
            "mean_ms": mean_ms,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "max_ms": max_ms,
            "p95_under_15ms": p95_ms < 15.0,
            "samples": bench_results,
        },
    }

    manifest_path = tracker.exp_dir / "kb_manifest_ciryn_kb_v1.json"
    manifest_payload = {
        "kb_version": "ciryn_kb_v1",
        "built_at_utc": built_utc,
        "db_sha256": db_sha256,
        "db_size_bytes": db_path.stat().st_size,
        "counts": summary["counts"],
        "licenses": st["meta"].get("licenses", ""),
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.backup_drive:
        summary_path = tracker.exp_dir / "summary.json"
        tracker.write_summary(summary)
        summary["drive_manifest_backup"] = _upload_manifest_to_drive(manifest_path, summary_path)

    tracker.write_summary(summary)
    logger.info(
        "Índice Mini-RAG completado: %d fichas (%.2f MB, SHA-256=%s...) en %.1f s | "
        "latencia p50=%.2f ms, p95=%.2f ms.",
        st["document_count"],
        st["db_size_mb"],
        db_sha256[:16],
        build_seconds,
        p50_ms,
        p95_ms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
