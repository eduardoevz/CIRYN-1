"""Motor de inferencia local optimizado de CIRYN-1 (KV-cache, samplers, ChatML y CLI)."""

from ciryn.inference.chat_manager import ChatContextManager, ChatRole, ChatTurn, PreparedPrompt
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
    "StreamChunk",
    "apply_min_p_filter",
    "apply_no_repeat_ngram_filter",
    "apply_repetition_penalty",
    "load_inference_bundle",
    "sample_next_token",
]
