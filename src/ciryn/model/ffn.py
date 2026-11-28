"""Red Feed-Forward SwiGLU (Shazeer, 2020) para bloques Transformer de CIRYN-1."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ciryn.config.schema import ModelConfig


class SwiGLU(nn.Module):
    """SwiGLU: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        out: Tensor = self.w_down(self.dropout(gated))
        return out
