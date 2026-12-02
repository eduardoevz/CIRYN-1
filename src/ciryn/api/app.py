"""Servidor API local FastAPI para CIRYN-1 con streaming SSE y control de concurrencia."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from ciryn.api.schemas import (
    ChatRequest,
    ChatResponse,
    ChatTiming,
    ChatUsage,
    HealthResponse,
    ModelInfoResponse,
    RAGSourceOut,
)
from ciryn.config.schema import InferenceConfig
from ciryn.inference.chat_manager import ChatTurn
from ciryn.inference.generator import CIRYNGenerator, StreamChunk
from ciryn.inference.loader import load_inference_bundle
from ciryn.inference.sampling import GenerationParams
from ciryn.rag import LocalRAGRetriever, LocalRAGStore

DISCLAIMER_ES = (
    "CIRYN-1-Small es un modelo experimental local (10.62M parámetros) entrenado 100% "
    "desde cero por CIRYN en CPU. Puede cometer errores factuales; no utilizar para "
    "decisiones médicas, legales o financieras."
)
DISCLAIMER_EN = (
    "CIRYN-1-Small is a local experimental model (10.62M parameters) trained 100% from "
    "scratch by CIRYN on CPU. It can make factual mistakes; do not use for medical, "
    "legal, or financial advice."
)


@dataclass
class APIRuntime:
    """Estado interno de ejecución del servidor FastAPI local."""

    infer_cfg: InferenceConfig
    repo_root: Path
    num_threads: int = 4
    generator: CIRYNGenerator | None = None
    rag_retriever: LocalRAGRetriever | None = None
    started_at: float = field(default_factory=time.perf_counter)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    load_error: str | None = None


def _current_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _resolve_generation_params(req: ChatRequest, cfg: InferenceConfig) -> GenerationParams:
    return GenerationParams(
        max_new_tokens=(
            req.max_new_tokens if req.max_new_tokens is not None else cfg.max_new_tokens
        ),
        temperature=req.temperature if req.temperature is not None else cfg.temperature,
        top_k=req.top_k if req.top_k is not None else cfg.top_k,
        top_p=req.top_p if req.top_p is not None else cfg.top_p,
        min_p=req.min_p if req.min_p is not None else cfg.min_p,
        repetition_penalty=(
            req.repetition_penalty
            if req.repetition_penalty is not None
            else cfg.repetition_penalty
        ),
        no_repeat_ngram_size=(
            req.no_repeat_ngram_size
            if req.no_repeat_ngram_size is not None
            else cfg.no_repeat_ngram_size
        ),
        seed=req.seed,
        use_cache=cfg.use_cache,
    )


def create_app(
    *,
    infer_cfg: InferenceConfig | None = None,
    generator: CIRYNGenerator | None = None,
    rag_retriever: LocalRAGRetriever | None = None,
    repo_root: Path | None = None,
    num_threads: int = 4,
    logger: logging.Logger | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI local (inyectable para pruebas unitarias e integración)."""
    cfg = infer_cfg or InferenceConfig()
    root = (repo_root or Path.cwd()).resolve()
    log = logger or logging.getLogger("ciryn.api")
    runtime = APIRuntime(
        infer_cfg=cfg,
        repo_root=root,
        num_threads=num_threads,
        generator=generator,
        rag_retriever=rag_retriever,
    )

    def _init_default_rag(engine: CIRYNGenerator) -> None:
        if runtime.rag_retriever is not None:
            return
        db_path = (
            cfg.rag_db_path if cfg.rag_db_path.is_absolute() else (root / cfg.rag_db_path)
        )
        store = LocalRAGStore(db_path)
        if not store.exists:
            log.info(
                "Base Mini-RAG local no presente en %s; el servidor operará sin RAG.",
                db_path,
            )
            return
        try:
            retriever = LocalRAGRetriever(
                store,
                engine.tokenizer,
                top_k=cfg.rag_top_k,
                max_context_tokens=cfg.rag_max_context_tokens,
                min_score=cfg.rag_min_score,
                min_term_coverage=cfg.rag_min_term_coverage,
            )
            st = retriever.stats()
            runtime.rag_retriever = retriever
            log.info(
                "Mini-RAG local SQLite FTS5 listo: %d fichas (%.2f MB) en %s",
                st.get("document_count", 0),
                st.get("db_size_mb", 0.0),
                db_path,
            )
        except Exception as exc:  # pragma: no cover - degradación elegante en disco
            log.warning("No se pudo inicializar el Mini-RAG local (%s); continuando sin RAG.", exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if runtime.generator is None:
            try:
                rel_dir = (
                    cfg.release_dir if cfg.release_dir.is_absolute() else (root / cfg.release_dir)
                )
                tok_dir = (
                    cfg.tokenizer_dir
                    if cfg.tokenizer_dir.is_absolute()
                    else (root / cfg.tokenizer_dir)
                )
                model, tokenizer, info = await anyio.to_thread.run_sync(
                    lambda: load_inference_bundle(
                        rel_dir,
                        tok_dir,
                        verify_checksums=cfg.verify_checksums,
                        num_threads=runtime.num_threads,
                    )
                )
                runtime.generator = CIRYNGenerator(
                    model,
                    tokenizer,
                    info,
                    system_prompt_es=cfg.system_prompt_es,
                    system_prompt_en=cfg.system_prompt_en,
                    use_prefix_cache=cfg.use_prefix_cache,
                )
                if cfg.use_prefix_cache:
                    warmed = await anyio.to_thread.run_sync(
                        runtime.generator.warm_system_prefix_cache
                    )
                    log.info("Caché KV de prompts de sistema precalentado: %s", warmed)
                await anyio.to_thread.run_sync(_init_default_rag, runtime.generator)
                log.info(
                    "Modelo cargado en API local: %s (SHA256=%s..., %.3f s)",
                    info.release_version,
                    info.model_sha256[:16],
                    info.load_seconds,
                )
            except Exception as exc:  # pragma: no cover - errores de arranque en disco
                runtime.load_error = str(exc)
                log.exception("Error cargando el modelo CIRYN-1 al iniciar la API: %s", exc)
        else:
            if cfg.use_prefix_cache:
                runtime.generator.warm_system_prefix_cache()
            _init_default_rag(runtime.generator)
        yield

    app = FastAPI(
        title="CIRYN-1 Local Inference API",
        version="1.1.0",
        description=(
            "Servidor local 100% offline para inferencia conversacional y Mini-RAG "
            "SQLite FTS5/BM25 de CIRYN-1 en CPU."
        ),
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    def _require_engine() -> CIRYNGenerator:
        if runtime.generator is None:
            detail = runtime.load_error or "El modelo CIRYN-1 aún no está cargado."
            raise HTTPException(status_code=503, detail=detail)
        return runtime.generator

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        uptime = round(time.perf_counter() - runtime.started_at, 2)
        if runtime.load_error is not None:
            raise HTTPException(status_code=503, detail=runtime.load_error)
        gen = runtime.generator
        return HealthResponse(
            status="ok" if gen is not None else "loading",
            model_loaded=gen is not None,
            release_version=gen.info.release_version if gen is not None else None,
            busy=runtime.lock.locked(),
            ram_rss_mb=_current_rss_mb(),
            uptime_seconds=uptime,
        )

    @app.get("/model/info", response_model=ModelInfoResponse)
    async def model_info() -> ModelInfoResponse:
        engine = _require_engine()
        info = engine.info
        rag_payload: dict[str, Any]
        if runtime.rag_retriever is not None and runtime.rag_retriever.available:
            st = runtime.rag_retriever.stats()
            rag_payload = {
                "available": True,
                "enabled_default": cfg.rag_enabled_default,
                "document_count": st.get("document_count", 0),
                "db_size_mb": st.get("db_size_mb", 0.0),
                "top_k_default": cfg.rag_top_k,
                "max_context_tokens": cfg.rag_max_context_tokens,
                "engine": "sqlite_fts5_bm25",
            }
        else:
            rag_payload = {
                "available": False,
                "enabled_default": False,
                "document_count": 0,
                "db_size_mb": 0.0,
                "top_k_default": cfg.rag_top_k,
                "max_context_tokens": cfg.rag_max_context_tokens,
                "engine": "sqlite_fts5_bm25",
            }
        return ModelInfoResponse(
            model_name=info.model_name,
            release_version=info.release_version,
            stage=info.stage,
            parameters=info.parameters,
            max_seq_len=info.max_seq_len,
            vocab_size=info.vocab_size,
            model_sha256=info.model_sha256,
            model_size_mb=round(info.model_size_bytes / (1024.0 * 1024.0), 2),
            tokenizer_version=info.tokenizer_version,
            tokenizer_sha256=info.tokenizer_sha256,
            device=info.device,
            dtype=info.dtype,
            num_threads=info.num_threads,
            load_seconds=info.load_seconds,
            supported_languages=["es", "en"],
            default_system_prompts={
                "es": cfg.system_prompt_es,
                "en": cfg.system_prompt_en,
            },
            default_generation={
                "max_new_tokens": cfg.max_new_tokens,
                "temperature": cfg.temperature,
                "top_k": cfg.top_k,
                "top_p": cfg.top_p,
                "min_p": cfg.min_p,
                "repetition_penalty": cfg.repetition_penalty,
                "no_repeat_ngram_size": cfg.no_repeat_ngram_size,
                "use_cache": cfg.use_cache,
                "use_prefix_cache": cfg.use_prefix_cache,
                "rag_enabled_default": rag_payload["enabled_default"],
                "rag_top_k": cfg.rag_top_k,
            },
            rag=rag_payload,
            disclaimer_es=DISCLAIMER_ES,
            disclaimer_en=DISCLAIMER_EN,
        )

    @app.post("/v1/chat", response_model=None)
    async def chat(req: ChatRequest, request: Request) -> ChatResponse | EventSourceResponse:
        engine = _require_engine()

        if len(req.messages) > cfg.max_messages_per_request:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Se excedió el máximo de {cfg.max_messages_per_request} mensajes "
                    f"por petición."
                ),
            )
        for msg in req.messages:
            if len(msg.content) > cfg.max_message_chars:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Un mensaje excede el límite de {cfg.max_message_chars} caracteres."
                    ),
                )

        turns = [ChatTurn(role=m.role, content=m.content) for m in req.messages]
        params = _resolve_generation_params(req, cfg)

        # Mini-RAG local opcional y presupuestado (Fase 15 — degradación elegante si no existe DB)
        rag_wanted = req.rag_enabled if req.rag_enabled is not None else cfg.rag_enabled_default
        sources_out: list[RAGSourceOut] = []
        rag_retrieval_ms: float | None = None
        asst_prefix = ""
        if rag_wanted and runtime.rag_retriever is not None and runtime.rag_retriever.available:
            retriever = runtime.rag_retriever
            turns, rag_res = await anyio.to_thread.run_sync(
                lambda: retriever.augment_turns(
                    turns,
                    language=req.language,
                    top_k=req.rag_top_k,
                )
            )
            rag_retrieval_ms = rag_res.retrieval_ms
            if rag_res.has_context:
                sources_out = [RAGSourceOut(**s.to_dict()) for s in rag_res.sources]
                asst_prefix = rag_res.assistant_prefix(req.language)

        # Control estricto de concurrencia CPU (R9.3): 1 generación simultánea
        if runtime.lock.locked():
            raise HTTPException(
                status_code=429,
                detail=(
                    "CIRYN-1 está atendiendo otra generación en CPU. "
                    "Intenta de nuevo en unos segundos."
                ),
                headers={"Retry-After": "2"},
            )
        await runtime.lock.acquire()

        if not req.stream:
            try:
                result = await anyio.to_thread.run_sync(
                    lambda: engine.generate_chat(
                        turns,
                        params,
                        language=req.language,
                        assistant_prefix=asst_prefix,
                    )
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            finally:
                runtime.lock.release()

            return ChatResponse(
                model_version=engine.info.release_version,
                reply=result.reply,
                finish_reason=result.finish_reason,
                usage=ChatUsage(
                    prompt_tokens=result.prompt_tokens,
                    generated_tokens=result.generated_tokens,
                    total_tokens=result.prompt_tokens + result.generated_tokens,
                    truncated_turns=result.truncated_turns,
                    user_message_truncated=result.user_message_truncated,
                ),
                timing=ChatTiming(
                    ttft_ms=result.ttft_ms,
                    elapsed_seconds=result.elapsed_seconds,
                    tokens_per_sec=result.tokens_per_sec,
                ),
                sources=sources_out,
                rag_retrieval_ms=rag_retrieval_ms,
            )

        # Modo streaming SSE no bloqueante con cancelación cooperativa (R9.2)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[StreamChunk | Exception | None] = asyncio.Queue()
        cancel_event = threading.Event()
        sources_dicts = [s.model_dump() for s in sources_out]

        def _worker() -> None:
            try:
                for chunk in engine.stream_chat(
                    turns,
                    params,
                    language=req.language,
                    cancel_event=cancel_event,
                    assistant_prefix=asst_prefix,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:  # pragma: no cover - protección de hilo productor
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker_thread = threading.Thread(target=_worker, name="ciryn-sse-gen", daemon=True)
        worker_thread.start()

        async def event_stream() -> AsyncIterator[dict[str, str]]:
            accumulated: list[str] = []
            try:
                if sources_dicts:
                    yield {
                        "event": "sources",
                        "data": json.dumps(
                            {
                                "sources": sources_dicts,
                                "retrieval_ms": rag_retrieval_ms,
                            },
                            ensure_ascii=False,
                        ),
                    }
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.15)
                    except TimeoutError:
                        continue

                    if item is None:
                        break
                    if isinstance(item, Exception):
                        err_payload = {"error": str(item)}
                        yield {
                            "event": "error",
                            "data": json.dumps(err_payload, ensure_ascii=False),
                        }
                        break

                    if item.text_delta:
                        accumulated.append(item.text_delta)

                    if not item.is_final:
                        payload: dict[str, Any] = {
                            "index": item.index,
                            "token_id": item.token_id,
                            "text": item.text_delta,
                        }
                        yield {
                            "event": "delta",
                            "data": json.dumps(payload, ensure_ascii=False),
                        }
                    else:
                        if item.text_delta:
                            yield {
                                "event": "delta",
                                "data": json.dumps(
                                    {
                                        "index": item.index,
                                        "token_id": item.token_id,
                                        "text": item.text_delta,
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        done_payload = {
                            "model_version": engine.info.release_version,
                            "reply": "".join(accumulated).strip(),
                            "finish_reason": item.finish_reason,
                            "usage": {
                                "prompt_tokens": item.prompt_tokens,
                                "generated_tokens": item.generated_tokens,
                                "total_tokens": item.prompt_tokens + item.generated_tokens,
                                "truncated_turns": item.truncated_turns,
                                "user_message_truncated": item.user_message_truncated,
                            },
                            "timing": {
                                "ttft_ms": item.ttft_ms,
                                "elapsed_seconds": item.elapsed_seconds,
                                "tokens_per_sec": item.tokens_per_sec,
                            },
                            "sources": sources_dicts,
                            "rag_retrieval_ms": rag_retrieval_ms,
                        }
                        yield {
                            "event": "done",
                            "data": json.dumps(done_payload, ensure_ascii=False),
                        }
            finally:
                cancel_event.set()
                try:
                    with anyio.CancelScope(shield=True):
                        await anyio.to_thread.run_sync(worker_thread.join, 5.0)
                finally:
                    if runtime.lock.locked():
                        runtime.lock.release()

        return EventSourceResponse(
            event_stream(),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
