"""Fijación determinista de semillas para reproducibilidad de experimentos (Regla 9)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Fija las semillas de Python, NumPy y PyTorch CPU."""
    if seed < 0:
        raise ValueError(f"La semilla debe ser >= 0, se recibió: {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
