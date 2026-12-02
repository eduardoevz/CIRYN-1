"""Almacén local SQLite FTS5 + BM25 para el Mini-RAG 100 % offline de CIRYN-1 (Fase 15)."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ciryn.rag.normalizer import (
    build_fts5_match_query,
    extract_query_terms,
    normalize_search_text,
)


@dataclass(frozen=True)
class RAGDocument:
    """Ficha documental inmutable para indexación en SQLite FTS5."""

    doc_id: str
    title: str
    body: str
    language: Literal["es", "en"]
    source_name: str
    source_uri: str
    license: str
    priority: float = 1.0
    token_count: int = 0


@dataclass(frozen=True)
class RAGHit:
    """Resultado recuperado y verificado por SQLite FTS5/BM25."""

    doc_id: str
    title: str
    body: str
    snippet: str
    language: str
    source_name: str
    source_uri: str
    license: str
    priority: float
    bm25_score: float
    score: float
    term_coverage: float
    matched_terms: int
    exact_title_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "snippet": self.snippet,
            "language": self.language,
            "source_name": self.source_name,
            "source_uri": self.source_uri,
            "license": self.license,
            "score": round(self.score, 4),
        }


_SCHEMA_SQL = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    language TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    license TEXT NOT NULL,
    priority REAL NOT NULL DEFAULT 1.0,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX idx_documents_lang ON documents(language);
CREATE INDEX idx_documents_source ON documents(source_name);

CREATE VIRTUAL TABLE documents_fts USING fts5(
    title,
    body,
    content='documents',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE kb_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _make_snippet(body: str, max_chars: int = 240) -> str:
    clean = " ".join(body.split())
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{clipped}..." if clipped else clean[:max_chars]


class LocalRAGStore:
    """Interfaz segura de construcción atómica y consulta solo-lectura sobre SQLite FTS5."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self._cached_doc_count: int | None = None

    @property
    def exists(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def _connect_ro(self) -> sqlite3.Connection:
        if not self.exists:
            raise FileNotFoundError(f"Base de conocimiento RAG no encontrada: {self.db_path}")
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        con.row_factory = sqlite3.Row
        return con

    @classmethod
    def build_atomic(
        cls,
        db_path: Path,
        documents: Iterable[RAGDocument],
        *,
        metadata: dict[str, str] | None = None,
    ) -> LocalRAGStore:
        """Construye la base SQLite FTS5 atómicamente (`.tmp` -> `os.replace`)."""
        target = db_path.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        con = sqlite3.connect(tmp_path)
        try:
            con.execute("PRAGMA journal_mode=OFF")
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA temp_store=MEMORY")
            con.executescript(_SCHEMA_SQL)

            rows = [
                (
                    d.doc_id,
                    d.title.strip(),
                    d.body.strip(),
                    d.language,
                    d.source_name.strip(),
                    d.source_uri.strip(),
                    d.license.strip(),
                    float(d.priority),
                    int(d.token_count),
                )
                for d in documents
                if d.title.strip() and d.body.strip()
            ]
            con.executemany(
                """
                INSERT OR REPLACE INTO documents
                    (doc_id, title, body, language, source_name, source_uri,
                     license, priority, token_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            con.execute(
                "INSERT INTO documents_fts(rowid, title, body) "
                "SELECT id, title, body FROM documents"
            )
            if metadata:
                con.executemany(
                    "INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)",
                    [(str(k), str(v)) for k, v in metadata.items()],
                )
            con.execute("ANALYZE")
            con.execute("PRAGMA optimize")
            con.commit()
        finally:
            con.close()

        os.replace(tmp_path, target)
        return cls(target)

    def replace_source_documents(
        self,
        source_name: str,
        documents: Sequence[RAGDocument],
        *,
        metadata_updates: dict[str, str] | None = None,
    ) -> int:
        """Reemplaza únicamente los documentos de una fuente (p. ej. `User Document`)."""
        if not self.exists:
            self.build_atomic(self.db_path, documents, metadata=metadata_updates)
            return len(documents)

        con = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            con.execute("DELETE FROM documents WHERE source_name = ?", (source_name,))
            rows = [
                (
                    d.doc_id,
                    d.title.strip(),
                    d.body.strip(),
                    d.language,
                    source_name,
                    d.source_uri.strip(),
                    d.license.strip(),
                    float(d.priority),
                    int(d.token_count),
                )
                for d in documents
                if d.title.strip() and d.body.strip()
            ]
            con.executemany(
                """
                INSERT OR REPLACE INTO documents
                    (doc_id, title, body, language, source_name, source_uri,
                     license, priority, token_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            con.execute("INSERT INTO documents_fts(documents_fts) VALUES('rebuild')")
            if metadata_updates:
                con.executemany(
                    "INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)",
                    [(str(k), str(v)) for k, v in metadata_updates.items()],
                )
            con.execute("PRAGMA optimize")
            con.commit()
        finally:
            con.close()
        self._cached_doc_count = None
        return len(rows)

    def stats(self) -> dict[str, Any]:
        """Devuelve estadísticas auditables del índice local sin alterar la base."""
        if not self.exists:
            return {"available": False, "document_count": 0, "db_path": str(self.db_path)}
        with self._connect_ro() as con:
            total = int(con.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            by_lang = {
                str(r[0]): int(r[1])
                for r in con.execute(
                    "SELECT language, COUNT(*) FROM documents GROUP BY language"
                ).fetchall()
            }
            by_source = {
                str(r[0]): int(r[1])
                for r in con.execute(
                    "SELECT source_name, COUNT(*) FROM documents GROUP BY source_name"
                ).fetchall()
            }
            meta = {
                str(r[0]): str(r[1])
                for r in con.execute("SELECT key, value FROM kb_meta").fetchall()
            }
        self._cached_doc_count = total
        return {
            "available": True,
            "db_path": str(self.db_path),
            "db_size_mb": round(self.db_path.stat().st_size / (1024.0 * 1024.0), 2),
            "document_count": total,
            "by_language": by_lang,
            "by_source": by_source,
            "meta": meta,
        }

    def total_documents(self) -> int:
        if self._cached_doc_count is not None:
            return self._cached_doc_count
        if not self.exists:
            return 0
        with self._connect_ro() as con:
            self._cached_doc_count = int(
                con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            )
        return self._cached_doc_count

    def search(
        self,
        query_terms: Sequence[str],
        *,
        language: Literal["es", "en"] | None = None,
        operator: Literal["AND", "OR"] = "AND",
        limit: int = 12,
    ) -> list[RAGHit]:
        """Ejecuta búsqueda FTS5/BM25 segura y devuelve candidatos ordenados por relevancia."""
        match_expr = build_fts5_match_query(query_terms, operator=operator)
        if not match_expr or not self.exists:
            return []

        sql = """
            SELECT
                d.doc_id,
                d.title,
                d.body,
                d.language,
                d.source_name,
                d.source_uri,
                d.license,
                d.priority,
                -bm25(documents_fts, 4.0, 1.0) AS raw_bm25
            FROM documents_fts
            JOIN documents d ON d.id = documents_fts.rowid
            WHERE documents_fts MATCH ?
        """
        params: list[Any] = [match_expr]
        if language is not None:
            sql += " AND d.language = ?"
            params.append(language)
        sql += " ORDER BY bm25(documents_fts, 4.0, 1.0) ASC LIMIT ?"
        params.append(max(limit * 4, 24))

        with self._connect_ro() as con:
            rows = con.execute(sql, params).fetchall()

        norm_q_terms = [normalize_search_text(t) for t in query_terms if normalize_search_text(t)]
        q_set = set(norm_q_terms)
        n_q = max(1, len(q_set))

        hits: list[RAGHit] = []
        for row in rows:
            title = str(row["title"])
            body = str(row["body"])
            priority = float(row["priority"])
            raw_bm25 = max(0.0, float(row["raw_bm25"]))

            title_norm = normalize_search_text(title)
            title_tokens = set(title_norm.split())
            title_content_tokens = set(extract_query_terms(title, language="auto")) or title_tokens
            combined_tokens = set(normalize_search_text(f"{title} {body}").split())

            matched = sum(1 for t in q_set if t in combined_tokens)
            coverage = matched / n_q
            exact_title_hit = bool(title_content_tokens) and title_content_tokens.issubset(q_set)

            # Puntuación combinada interpretable: BM25 ponderado + cobertura + prioridad + título
            title_bonus = 3.5 if exact_title_hit else (1.0 if title_content_tokens & q_set else 0.0)
            combined_score = (raw_bm25 * priority) + (coverage * 4.0) + title_bonus

            hits.append(
                RAGHit(
                    doc_id=str(row["doc_id"]),
                    title=title,
                    body=body,
                    snippet=_make_snippet(body),
                    language=str(row["language"]),
                    source_name=str(row["source_name"]),
                    source_uri=str(row["source_uri"]),
                    license=str(row["license"]),
                    priority=priority,
                    bm25_score=raw_bm25,
                    score=combined_score,
                    term_coverage=coverage,
                    matched_terms=matched,
                    exact_title_hit=exact_title_hit,
                )
            )

        hits.sort(
            key=lambda h: (h.exact_title_hit, h.term_coverage, h.score),
            reverse=True,
        )
        return hits[:limit]
