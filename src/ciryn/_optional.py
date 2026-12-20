"""Importación perezosa de dependencias opcionales del extra `data` (L3, Fase 16)."""

from __future__ import annotations

import importlib
from typing import Any


def import_data_extra(module: str, *, feature: str) -> Any:
    """Importa `module` bajo demanda; si falta, indica cómo instalar el extra `data`."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"{feature} requiere el paquete opcional '{module.split('.')[0]}' "
            "(extra `data`). Instálalo con: uv sync --extra data"
        ) from exc
