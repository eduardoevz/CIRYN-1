"""Construcción de optimizador AdamW (decay 2D / sin decay 1D) y Cosine Warmup LR."""

from __future__ import annotations

import math

import torch
from torch import nn

from ciryn.config.schema import TrainConfig


def collect_unique_trainable_params(model: nn.Module) -> list[nn.Parameter]:
    """Devuelve parámetros entrenables únicos evitando duplicación por Weight Tying."""
    seen_ptrs: set[int] = set()
    unique: list[nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        unique.append(param)
    return unique


def build_adamw_optimizer(
    model: nn.Module,
    cfg: TrainConfig,
) -> tuple[torch.optim.AdamW, dict[str, int]]:
    """Crea AdamW separando tensores 2D+ (con weight_decay) de 1D (sin weight_decay)."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for param in collect_unique_trainable_params(model):
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.lr_max,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )

    stats = {
        "decay_tensors": len(decay_params),
        "decay_params": sum(p.numel() for p in decay_params),
        "no_decay_tensors": len(no_decay_params),
        "no_decay_params": sum(p.numel() for p in no_decay_params),
        "total_unique_params": sum(p.numel() for p in decay_params)
        + sum(p.numel() for p in no_decay_params),
    }
    return optimizer, stats


def compute_cosine_warmup_lr(
    step: int,
    *,
    max_steps: int,
    warmup_steps: int,
    lr_max: float,
    lr_min: float,
) -> float:
    """Calcula el learning rate Cosine con Warmup lineal para el paso 0-indexado `step`.

    Convención:
    - `step` recorre `0, 1, ..., max_steps - 1` (antes de ejecutar cada actualización).
    - Si `warmup_steps > 0`:
      - Para `step < warmup_steps`: rampa lineal desde `lr_max / warmup_steps` en `step = 0`
        hasta exactamente `lr_max` en `step = warmup_steps - 1`.
      - Para `warmup_steps <= step < max_steps`: decaimiento cosenoidal suave hasta `lr_min`
        en `step = max_steps - 1`.
    - Si `warmup_steps == 0`:
      - Decaimiento cosenoidal directo desde `lr_max` en `step = 0` hasta `lr_min` en
        `step = max_steps - 1`.
    """
    if step < 0:
        raise ValueError(f"step debe ser >= 0, se recibió: {step}")
    if max_steps < 1:
        raise ValueError(f"max_steps debe ser >= 1, se recibió: {max_steps}")
    if warmup_steps < 0 or warmup_steps > max_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) debe estar en [0, max_steps ({max_steps})]."
        )
    if lr_min > lr_max:
        raise ValueError(f"lr_min ({lr_min}) no puede exceder lr_max ({lr_max}).")

    if warmup_steps > 0:
        one_based = step + 1
        if one_based <= warmup_steps:
            return lr_max * (float(one_based) / float(warmup_steps))
        if one_based >= max_steps:
            return lr_min
        decay_ratio = float(one_based - warmup_steps) / float(max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return lr_min + coeff * (lr_max - lr_min)

    if max_steps == 1:
        return lr_max
    if step >= max_steps - 1:
        return lr_min
    decay_ratio = float(step) / float(max_steps - 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return lr_min + coeff * (lr_max - lr_min)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Aplica `lr` de forma uniforme a todos los grupos de parámetros del optimizador."""
    for group in optimizer.param_groups:
        group["lr"] = lr
