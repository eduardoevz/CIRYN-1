"""Recuperador Mini-RAG presupuestado en tokens y acoplado al contrato Fase 14."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ciryn.inference.chat_manager import ChatTurn, format_rag_context_prompt
from ciryn.rag.normalizer import (
    extract_query_terms,
    normalize_search_text,
    should_skip_retrieval,
)
from ciryn.rag.store import LocalRAGStore, RAGHit
from ciryn.tokenizer.wrapper import CIRYNTokenizer

_YEAR_4D_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2}|21[0-9]{2})\b")


@dataclass(frozen=True)
class RAGRetrievalResult:
    """Resultado completo de una operación de recuperación local."""

    context_text: str
    sources: tuple[RAGHit, ...]
    retrieval_ms: float
    skipped_reason: str | None = None

    @property
    def has_context(self) -> bool:
        return bool(self.context_text and self.sources)

    def assistant_prefix(self, language: Literal["es", "en"] = "es") -> str:
        """Prefijo de apertura BPE exacto (sin espacio final) cuando el RAG encontró evidencia."""
        if not self.has_context:
            return ""
        return "Based on the context:" if language == "en" else "Según el contexto:"

    def to_sources_payload(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.sources]


class LocalRAGRetriever:
    """Recupera fichas locales SQLite FTS5/BM25 con compuerta anti-ruido y tope `<= 140` tokens."""

    def __init__(
        self,
        store: LocalRAGStore,
        tokenizer: CIRYNTokenizer,
        *,
        top_k: int = 2,
        max_context_tokens: int = 140,
        min_score: float = 2.0,
        min_term_coverage: float = 0.5,
    ) -> None:
        self.store = store
        self.tokenizer = tokenizer
        self.top_k = max(1, int(top_k))
        self.max_context_tokens = max(32, int(max_context_tokens))
        self.min_score = max(0.0, float(min_score))
        self.min_term_coverage = max(0.0, min(1.0, float(min_term_coverage)))

    @property
    def available(self) -> bool:
        return self.store.exists

    def stats(self) -> dict[str, Any]:
        info = self.store.stats()
        info["top_k_default"] = self.top_k
        info["max_context_tokens"] = self.max_context_tokens
        info["min_score"] = self.min_score
        return info

    def _passes_gate(
        self,
        hit: RAGHit,
        *,
        query_terms: Sequence[str],
        total_docs: int,
        query_years: Sequence[str] = (),
        strict_bilingual: bool = False,
    ) -> bool:
        n_query_terms = len(query_terms)
        q_set = {normalize_search_text(t) for t in query_terms if normalize_search_text(t)}
        doc_tokens = set(normalize_search_text(f"{hit.title} {hit.body}").split())
        true_matched = sum(1 for t in q_set if t in doc_tokens) if q_set else hit.matched_terms
        true_cov = (true_matched / len(q_set)) if q_set else hit.term_coverage

        min_cov = max(self.min_term_coverage, 0.67) if strict_bilingual else self.min_term_coverage
        if true_cov < min_cov:
            return False
        if n_query_terms >= 2 and true_matched < 2 and not hit.exact_title_hit:
            return False
        # Evitar disparos ruidosos de Wikipedia en consultas casuales sin anclaje en título
        if hit.source_name != "User Document" and total_docs >= 20:
            title_toks = set(extract_query_terms(hit.title, language="auto")) or set(
                normalize_search_text(hit.title).split()
            )
            has_title_overlap = bool(title_toks & q_set)
            if not hit.exact_title_hit and not has_title_overlap and true_cov < 0.75:
                return False
            # En consultas de 1 solo término genérico, exigir coincidencia exacta de título
            if n_query_terms == 1 and not hit.exact_title_hit:
                return False
        # Consistencia temporal: si la pregunta exige un año explícito (ej. 2042), el documento
        # debe contener ese año para evitar inyectar fichas de otros años como ruido.
        if query_years:
            if not all(yr in doc_tokens for yr in query_years):
                return False
        # En bases reales (>= 20 fichas) exigimos puntaje BM25 mínimo para evitar ruido genérico
        if total_docs >= 20 and hit.bm25_score < self.min_score:
            return False
        return True

    def _fit_tokens(self, text: str, max_tokens: int) -> str:
        ids = self.tokenizer.encode(text)
        if len(ids) <= max_tokens:
            return text
        if max_tokens <= 4:
            return ""
        decoded = self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).strip()
        # Evitar cortar a mitad de frase cuando hay un punto previo razonable
        last_dot = decoded.rfind(".")
        if last_dot >= len(decoded) // 2:
            return decoded[: last_dot + 1].strip()
        return decoded

    def retrieve(
        self,
        query: str,
        *,
        language: Literal["es", "en"] = "es",
        top_k: int | None = None,
    ) -> RAGRetrievalResult:
        """Recupera y formatea contexto local relevante respetando `max_context_tokens`."""
        t0 = time.perf_counter()
        if not self.store.exists:
            return RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                skipped_reason="store_unavailable",
            )

        skip = should_skip_retrieval(query)
        if skip is not None:
            return RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                skipped_reason=skip,
            )

        terms = extract_query_terms(query, language=language)
        if not terms:
            terms = extract_query_terms(query, language="auto")
        if not terms:
            return RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                skipped_reason="insufficient_terms",
            )

        k = max(1, min(5, int(top_k if top_k is not None else self.top_k)))
        total_docs = self.store.total_documents()
        query_years = tuple(dict.fromkeys(_YEAR_4D_RE.findall(query)))

        # 1) Búsqueda rápida y estricta AND en el idioma preferido (< 3 ms)
        candidates = self.store.search(terms, language=language, operator="AND", limit=12)
        accepted = [
            h
            for h in candidates
            if self._passes_gate(
                h,
                query_terms=terms,
                total_docs=total_docs,
                query_years=query_years,
            )
        ]

        # 2) Fallback focalizado (solo pares clave AND de los 2 términos más largos/específicos)
        # Evita escaneos OR lentos (>15 ms) y ruidosos sobre 25,000 artículos de Wikipedia.
        if not accepted and len(terms) >= 3:
            key_pair = sorted(terms, key=len, reverse=True)[:2]
            pair_cands = self.store.search(key_pair, language=language, operator="AND", limit=12)
            accepted = [
                h
                for h in pair_cands
                if self._passes_gate(
                    h,
                    query_terms=terms,
                    total_docs=total_docs,
                    query_years=query_years,
                )
            ]

        # 3) Fallback bilingüe estricto solo si no hubo coincidencia en el idioma preferido
        if not accepted:
            other_lang: Literal["es", "en"] = "en" if language == "es" else "es"
            cross_cands = self.store.search(terms, language=other_lang, operator="AND", limit=8)
            accepted = [
                h
                for h in cross_cands
                if self._passes_gate(
                    h,
                    query_terms=terms,
                    total_docs=total_docs,
                    query_years=query_years,
                    strict_bilingual=True,
                )
            ]

        if not accepted:
            return RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                skipped_reason="below_relevance_threshold",
            )

        selected: list[RAGHit] = []
        blocks: list[str] = []
        used_tokens = 0
        top1 = accepted[0]

        for idx, hit in enumerate(accepted):
            if len(selected) >= k:
                break
            # Si top-1 es una coincidencia exacta de título + 100% cobertura, evitar diluir
            # la atención del modelo de 10.62M con un segundo fragmento secundario.
            if (
                idx > 0
                and top1.exact_title_hit
                and top1.term_coverage >= 0.99
                and hit.source_name != "User Document"
            ):
                break
            if idx > 0 and hit.score < (top1.score * 0.72):
                break

            remaining = self.max_context_tokens - used_tokens
            if remaining < 16:
                break
            snippet_body = self._fit_tokens(hit.body.strip(), remaining)
            if not snippet_body:
                break
            toks = len(self.tokenizer.encode(snippet_body))
            if used_tokens + toks > self.max_context_tokens and blocks:
                break
            blocks.append(snippet_body)
            selected.append(hit)
            used_tokens += toks

        context_text = "\n".join(blocks).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not context_text:
            return RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=elapsed_ms,
                skipped_reason="empty_after_budget",
            )
        return RAGRetrievalResult(
            context_text=context_text,
            sources=tuple(selected),
            retrieval_ms=elapsed_ms,
            skipped_reason=None,
        )

    def augment_turns(
        self,
        turns: Sequence[ChatTurn],
        *,
        language: Literal["es", "en"] = "es",
        top_k: int | None = None,
    ) -> tuple[list[ChatTurn], RAGRetrievalResult]:
        """Inyecta contexto local únicamente en el último turno `user` preservando el historial."""
        if not turns or turns[-1].role != "user":
            return list(turns), RAGRetrievalResult(
                context_text="",
                sources=(),
                retrieval_ms=0.0,
                skipped_reason="no_user_turn",
            )

        last_user = turns[-1]
        res = self.retrieve(last_user.content, language=language, top_k=top_k)
        if not res.has_context:
            return list(turns), res

        wrapped = format_rag_context_prompt(
            last_user.content,
            res.context_text,
            language=language,
        )
        updated = list(turns[:-1])
        updated.append(ChatTurn(role="user", content=wrapped))
        return updated, res
