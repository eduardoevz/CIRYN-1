"""Arquitectura Decoder-only Transformer propia de CIRYN-1 (PyTorch puro, Fase 04)."""

from ciryn.model.attention import CausalSelfAttention, KVCache
from ciryn.model.ffn import SwiGLU
from ciryn.model.norm import RMSNorm
from ciryn.model.rope import RotaryEmbedding, apply_rotary_emb
from ciryn.model.transformer import CIRYNOutput, CIRYNTransformer, TransformerBlock

__all__ = [
    "CIRYNOutput",
    "CIRYNTransformer",
    "CausalSelfAttention",
    "KVCache",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "TransformerBlock",
    "apply_rotary_emb",
]
