"""Motor de inferencia local optimizado de CIRYN-1 (KV-cache, samplers, ChatML y CLI)."""

from ciryn.inference.chat_manager import (
    RAG_CONTEXT_CLOSE_EN,
    RAG_CONTEXT_CLOSE_ES,
    RAG_CONTEXT_OPEN_EN,
    RAG_CONTEXT_OPEN_ES,
    ChatContextManager,
    ChatRole,
    ChatTurn,
    PreparedPrompt,
    format_rag_context_prompt,
)
from ciryn.inference.generator import CIRYNGenerator, FinishReason, GenerationResult, StreamChunk
from ciryn.inference.loader import LoadedReleaseInfo, load_inference_bundle
from ciryn.inference.sampling import (
    GenerationParams,
    apply_min_p_filter,
    apply_no_repeat_ngram_filter,
    apply_repetition_penalty,
    sample_next_token,
)

__all__ = [
    "CIRYNGenerator",
    "ChatContextManager",
    "ChatRole",
    "ChatTurn",
    "FinishReason",
    "GenerationParams",
    "GenerationResult",
    "LoadedReleaseInfo",
    "PreparedPrompt",
    "RAG_CONTEXT_CLOSE_EN",
    "RAG_CONTEXT_CLOSE_ES",
    "RAG_CONTEXT_OPEN_EN",
    "RAG_CONTEXT_OPEN_ES",
    "StreamChunk",
    "apply_min_p_filter",
    "apply_no_repeat_ngram_filter",
    "apply_repetition_penalty",
    "format_rag_context_prompt",
    "load_inference_bundle",
    "sample_next_token",
]
