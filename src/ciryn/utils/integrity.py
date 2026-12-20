"""Verificación de integridad SHA-256 independiente de LF/CRLF para archivos de texto.

Los manifiestos `checksums.json` se generaron en Windows (checkout CRLF) y se verifican en
Linux/macOS (LF). Para archivos de texto (`.json`, `.md`, `.yaml`, `.yml`) se acepta que el
digest registrado corresponda al contenido en forma cruda, normalizado a LF o normalizado a
CRLF. Cualquier otra diferencia de bytes (corrupción real) altera los tres digests y se
rechaza. Los archivos binarios (`.safetensors`, `.pt`, `.bin`, ...) se hashean siempre en crudo.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

TEXT_SUFFIXES: frozenset[str] = frozenset({".json", ".md", ".yaml", ".yml"})

_CHUNK = 1024 * 1024


def is_text_hashable(path: Path) -> bool:
    """Indica si `path` se trata como texto (verificación insensible a finales de línea)."""
    return path.suffix.lower() in TEXT_SUFFIXES


def _raw_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_sha256(path: Path) -> set[str]:
    """Digests válidos de `path`: crudo y, si es texto, también variantes LF y CRLF."""
    if not is_text_hashable(path):
        return {_raw_sha256(path)}
    data = path.read_bytes()
    lf = re.sub(rb"\r\n?", b"\n", data)
    crlf = lf.replace(b"\n", b"\r\n")
    return {hashlib.sha256(variant).hexdigest() for variant in (data, lf, crlf)}


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """`True` si el contenido de `path` coincide con `expected_sha256` (ver módulo)."""
    return expected_sha256.strip().lower() in candidate_sha256(path)
