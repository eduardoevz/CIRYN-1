"""Paquete Mini-RAG 100 % local sobre SQLite FTS5/BM25 para CIRYN-1 (Fase 15 — ADR-009)."""

from ciryn.rag.ingest import (
    chunk_markdown_or_text_file,
    extract_clean_wikipedia_lead,
    iter_wikipedia_parquet_docs,
    load_curated_reference_docs,
    load_user_docs_directory,
)
from ciryn.rag.normalizer import (
    build_fts5_match_query,
    extract_query_terms,
    normalize_search_text,
    should_skip_retrieval,
    strip_diacritics_lower,
)
from ciryn.rag.retriever import LocalRAGRetriever, RAGRetrievalResult
from ciryn.rag.store import LocalRAGStore, RAGDocument, RAGHit

__all__ = [
    "LocalRAGRetriever",
    "LocalRAGStore",
    "RAGDocument",
    "RAGHit",
    "RAGRetrievalResult",
    "build_fts5_match_query",
    "chunk_markdown_or_text_file",
    "extract_clean_wikipedia_lead",
    "extract_query_terms",
    "iter_wikipedia_parquet_docs",
    "load_curated_reference_docs",
    "load_user_docs_directory",
    "normalize_search_text",
    "should_skip_retrieval",
    "strip_diacritics_lower",
]
