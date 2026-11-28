"""Normalización RMSNorm (Zhang & Sennrich, 2019) con estabilidad numérica FP32."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization sin término de sesgo."""

    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim debe ser >= 1, se recibió: {dim}")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_f32 * inv_rms).to(dtype=x.dtype)
        return normed * self.weight
