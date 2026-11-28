"""Lectura eficiente y determinista de splits tokenizados `uint16` mediante `np.memmap`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor


class MemmapDataset:
    """Dataset ligero sobre un archivo binario plano `np.uint16` para pretraining autoregresivo."""

    def __init__(self, bin_path: Path, seq_len: int) -> None:
        if not bin_path.exists():
            raise FileNotFoundError(f"Archivo de tokens no encontrado: {bin_path}")
        if seq_len < 1:
            raise ValueError(f"seq_len debe ser >= 1, se recibió: {seq_len}")

        self.bin_path = bin_path.resolve()
        self.seq_len = seq_len
        self._data: np.memmap[tuple[int], np.dtype[np.uint16]] = np.memmap(
            self.bin_path,
            dtype=np.uint16,
            mode="r",
        )
        self._num_tokens = int(self._data.shape[0])
        if self._num_tokens < seq_len + 1:
            self.close()
            raise ValueError(
                f"El archivo {bin_path.name} contiene {self._num_tokens} tokens, "
                f"insuficiente para seq_len + 1 ({seq_len + 1})."
            )
        self._max_start = self._num_tokens - seq_len - 1
        self._closed = False

    @property
    def num_tokens(self) -> int:
        """Número total de tokens `uint16` disponibles en el split."""
        return self._num_tokens

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"MemmapDataset ya fue cerrado: {self.bin_path}")

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[Tensor, Tensor]:
        """Muestrea un lote determinista `(x, y)` de forma `(B, T)` desplazado en 1 token."""
        self._ensure_open()
        if batch_size < 1:
            raise ValueError(f"batch_size debe ser >= 1, se recibió: {batch_size}")

        starts = rng.integers(0, self._max_start + 1, size=batch_size, dtype=np.int64)
        return self.get_batch_at_starts(starts)

    def get_batch_at_starts(self, starts: np.ndarray) -> tuple[Tensor, Tensor]:
        """Construye un lote `(x, y)` `int64` contiguo a partir de desplazamientos dados."""
        self._ensure_open()
        batch_size = int(starts.shape[0])
        width = self.seq_len + 1
        buf = np.empty((batch_size, width), dtype=np.int64)
        for row, start in enumerate(starts):
            idx = int(start)
            if idx < 0 or idx > self._max_start:
                raise IndexError(
                    f"Índice de inicio fuera de rango: {idx} (válido: 0..{self._max_start})"
                )
            buf[row] = self._data[idx : idx + width]

        x = torch.from_numpy(np.ascontiguousarray(buf[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(buf[:, 1:]))
        return x, y

    def iter_eval_batches(
        self,
        batch_size: int,
        max_batches: int,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        """Itera ventanas deterministas y representativas a lo largo de todo el split."""
        self._ensure_open()
        if batch_size < 1 or max_batches < 1:
            raise ValueError("batch_size y max_batches deben ser >= 1.")

        desired_windows = batch_size * max_batches
        non_overlap_windows = (self._num_tokens - 1) // self.seq_len

        if non_overlap_windows >= desired_windows:
            window_indices = np.linspace(
                0,
                non_overlap_windows - 1,
                num=desired_windows,
                dtype=np.int64,
            )
            starts = window_indices * self.seq_len
        else:
            available = min(desired_windows, self._max_start + 1)
            starts = np.linspace(0, self._max_start, num=available, dtype=np.int64)

        total = int(starts.shape[0])
        if total < batch_size:
            yield self.get_batch_at_starts(starts)
            return

        usable = (total // batch_size) * batch_size
        for offset in range(0, usable, batch_size):
            yield self.get_batch_at_starts(starts[offset : offset + batch_size])

    def close(self) -> None:
        """Cierra de forma segura el descriptor de memoria mapeada (crítico en Windows)."""
        if not self._closed:
            inner_mmap = getattr(self._data, "_mmap", None)
            if inner_mmap is not None:
                inner_mmap.close()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
