"""Rotary Position Embeddings (RoPE, Su et al., 2021) con soporte de KV-cache."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Aplica rotaciones posicionales RoPE a los tensores Q y K `(B, H, T, d_h)`."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class RotaryEmbedding(nn.Module):
    """Precalcula buffers no persistentes de cosenos y senos para RoPE."""

    cos_cached: Tensor
    sin_cached: Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) debe ser par para RoPE.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def get_cos_sin(
        self,
        seq_len: int,
        *,
        pos_offset: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor]:
        """Devuelve slices `(1, 1, seq_len, head_dim)` validando límites de contexto."""
        if pos_offset < 0:
            raise ValueError(f"pos_offset debe ser >= 0, se recibió: {pos_offset}")
        end = pos_offset + seq_len
        if end > self.max_seq_len:
            raise ValueError(
                f"Longitud total ({end}) excede max_seq_len ({self.max_seq_len})."
            )
        cos = self.cos_cached[:, :, pos_offset:end, :].to(dtype=dtype)
        sin = self.sin_cached[:, :, pos_offset:end, :].to(dtype=dtype)
        return cos, sin
