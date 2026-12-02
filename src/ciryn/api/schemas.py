"""Esquemas Pydantic v2 estrictos para la API local de CIRYN-1 (Fases 09–10)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ChatMessageIn(BaseModel):
    """Mensaje individual enviado al endpoint `POST /v1/chat`."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("El contenido del mensaje no puede estar vacío.")
        return stripped


class RAGSourceOut(BaseModel):
    """Cita local trazable recuperada por el motor Mini-RAG SQLite FTS5/BM25 (Fase 15)."""

    doc_id: str
    title: str
    snippet: str
    language: str
    source_name: str
    source_uri: str
    license: str
    score: float


class ChatRequest(BaseModel):
    """Contrato de petición para `POST /v1/chat` (modo JSON completo o SSE streaming)."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessageIn] = Field(min_length=1, max_length=128)
    language: Literal["es", "en"] = "es"
    stream: bool = False
    max_new_tokens: int | None = Field(default=None, ge=1, le=384)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0, le=1000)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=1.0, le=2.0)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0, le=8)
    seed: int | None = None
    rag_enabled: bool | None = None
    rag_top_k: int | None = Field(default=None, ge=1, le=5)

    @model_validator(mode="after")
    def validate_conversation_tail(self) -> ChatRequest:
        if self.messages[-1].role != "user":
            raise ValueError("El último mensaje de `messages` debe tener rol 'user'.")
        return self


class ChatUsage(BaseModel):
    """Estadísticas exactas de tokens y recorte de contexto."""

    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    truncated_turns: int
    user_message_truncated: bool


class ChatTiming(BaseModel):
    """Métricas de latencia y velocidad medidas en CPU local."""

    ttft_ms: float
    elapsed_seconds: float
    tokens_per_sec: float


class ChatResponse(BaseModel):
    """Respuesta completa de `POST /v1/chat` cuando `stream=false`."""

    model_version: str
    reply: str
    finish_reason: Literal["im_end", "eos", "length", "aborted"]
    usage: ChatUsage
    timing: ChatTiming
    sources: list[RAGSourceOut] = Field(default_factory=list)
    rag_retrieval_ms: float | None = None


class HealthResponse(BaseModel):
    """Respuesta de `GET /health`."""

    status: Literal["ok", "loading", "error"]
    model_loaded: bool
    release_version: str | None
    busy: bool
    ram_rss_mb: float
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    """Metadatos verificables y aviso transparente de `GET /model/info`."""

    model_name: str
    release_version: str
    stage: str
    parameters: int
    max_seq_len: int
    vocab_size: int
    model_sha256: str
    model_size_mb: float
    tokenizer_version: str
    tokenizer_sha256: str
    device: str
    dtype: str
    num_threads: int
    load_seconds: float
    supported_languages: list[str]
    default_system_prompts: dict[str, str]
    default_generation: dict[str, Any]
    rag: dict[str, Any] | None = None
    disclaimer_es: str
    disclaimer_en: str
