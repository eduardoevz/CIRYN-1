"""Bits por byte sobre textos que el modelo no vio.

`bits por byte = suma de nats / (bytes UTF-8 * ln 2)`. Se divide por los bytes del texto
original y no por los tokens, para poder seguir la evolución si cambia el tokenizador. Aun así
no es del todo neutral: con tokenizadores distintos solo orienta (arXiv 2611.04215).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ciryn.benchmark.cases import content_sha256
from ciryn.tokenizer.wrapper import CIRYNTokenizer

_BOOTSTRAP_SAMPLES = 2_000


class LikelihoodModel(Protocol):
    """Lo que hace falta para medir bits por byte."""

    def text_nats(self, text: str) -> tuple[float, int]:
        """Suma de nats de un documento y cuántos tokens se puntuaron."""
        ...


@dataclass(frozen=True)
class TextSet:
    """Documentos de prueba y su huella."""

    documents: tuple[str, ...]
    sha256: str


def _documents_from_bin(path: Path, tokenizer: CIRYNTokenizer) -> list[str]:
    """Recupera el texto de un `.bin` de CIRYN-Tok, con un documento por cada `eos`."""
    tokens = np.fromfile(path, dtype=np.uint16)
    ends = np.flatnonzero(tokens == tokenizer.eos_id)
    pieces = np.split(tokens, ends + 1)
    return [tokenizer.decode(p.tolist(), skip_special_tokens=True) for p in pieces if len(p)]


def load_text_set(path: Path, tokenizer: CIRYNTokenizer, *, max_documents: int) -> TextSet:
    """Lee `.jsonl` (`{"text": ...}`) o `.bin` y elige documentos repartidos por el archivo.

    La elección no depende del modelo, así que todos se miden con los mismos textos.
    """
    if not path.exists():
        raise FileNotFoundError(f"Textos de prueba no encontrados: {path.name}")
    if path.suffix == ".bin":
        documents = _documents_from_bin(path, tokenizer)
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        documents = [str(json.loads(line)["text"]) for line in lines if line.strip()]
    documents = [doc for doc in documents if doc.strip()]
    if not documents:
        raise ValueError(f"{path.name} no tiene documentos")
    if len(documents) > max_documents:
        step = len(documents) / max_documents
        documents = [documents[int(idx * step)] for idx in range(max_documents)]
    return TextSet(tuple(documents), content_sha256(documents))


def _bits_per_byte(nats: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    return np.asarray(nats.sum(axis=-1) / sizes.sum(axis=-1) / math.log(2.0))


def _resample(count: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, count, size=(_BOOTSTRAP_SAMPLES, count))


def evaluate_text_set(model: LikelihoodModel, texts: TextSet) -> dict[str, Any]:
    """Mide un conjunto de textos. El intervalo al 95 % remuestrea documentos."""
    rows = [(*model.text_nats(doc), len(doc.encode("utf-8"))) for doc in texts.documents]
    nats = np.asarray([row[0] for row in rows], dtype=np.float64)
    sizes = np.asarray([row[2] for row in rows], dtype=np.float64)
    tokens = sum(row[1] for row in rows)
    picks = _resample(len(rows))
    low, high = np.percentile(_bits_per_byte(nats[picks], sizes[picks]), [2.5, 97.5])
    return {
        "sha256": texts.sha256,
        "documents": len(rows),
        "bytes": int(sizes.sum()),
        "tokens": tokens,
        "bits_per_byte": round(float(_bits_per_byte(nats, sizes)), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "ppl": round(math.exp(min(float(nats.sum()) / tokens, 20.0)), 4),
        # Por documento, sin texto: permite comparar dos modelos documento a documento.
        "per_document": [[round(row[0], 4), row[2]] for row in rows],
    }


def compare_text_sets(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Diferencia de bits por byte en cada archivo. Un valor negativo es una mejora."""
    result: dict[str, dict[str, Any]] = {}
    for name in sorted(set(baseline) & set(candidate)):
        a, b = baseline[name], candidate[name]
        if a["sha256"] != b["sha256"]:
            raise ValueError(f"Los textos de {name} no son los mismos en los dos resultados")
        nats_a, nats_b = (
            np.asarray([row[0] for row in side["per_document"]], dtype=np.float64)
            for side in (a, b)
        )
        sizes = np.asarray([row[1] for row in a["per_document"]], dtype=np.float64)
        picks = _resample(len(sizes))
        low, high = np.percentile(
            _bits_per_byte((nats_b - nats_a)[picks], sizes[picks]), [2.5, 97.5]
        )
        result[name] = {
            "documents": len(sizes),
            "baseline": a["bits_per_byte"],
            "candidate": b["bits_per_byte"],
            "difference": round(float(_bits_per_byte(nats_b - nats_a, sizes)), 4),
            "ci_low": round(float(low), 4),
            "ci_high": round(float(high), 4),
            "verdict": "better" if high < 0 else "worse" if low > 0 else "no_clear_difference",
        }
    return result


def is_text_improvement(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Mejora si algún idioma mejora y ninguno empeora."""
    verdicts = [row["verdict"] for row in rows]
    return "better" in verdicts and "worse" not in verdicts
