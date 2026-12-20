"""Lectura eficiente y determinista de splits tokenizados `uint16` mediante `np.memmap`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from torch import Tensor


class EpochWindowSampler:
    """Recorre todas las ventanas barajadas por época y las reparte entre procesos.

    Dentro de una época ninguna ventana se repite ni llega a dos procesos. La posición es común a
    todos los procesos, así que el estado se puede reanudar con otro `world_size`.
    """

    def __init__(
        self, num_windows: int, *, seed: int, rank: int = 0, world_size: int = 1
    ) -> None:
        if num_windows < 1:
            raise ValueError(f"num_windows debe ser >= 1, se recibió: {num_windows}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank ({rank}) debe estar en [0, world_size ({world_size})).")
        self.num_windows = num_windows
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self._position = 0
        self._cached_epoch = -1
        self._cached_order: np.ndarray = np.empty(0, dtype=np.int64)

    @property
    def epoch(self) -> int:
        """Época en curso, desde 0."""
        return self._position // self.num_windows

    @property
    def cursor(self) -> int:
        """Ventanas ya repartidas de la época en curso, sumando todos los procesos."""
        return self._position % self.num_windows

    def _order(self, epoch: int) -> np.ndarray:
        if epoch != self._cached_epoch:
            rng = np.random.default_rng([self.seed, epoch])
            self._cached_order = rng.permutation(self.num_windows)
            self._cached_epoch = epoch
        return self._cached_order

    def next_indices(self, batch_size: int) -> np.ndarray:
        """Devuelve las ventanas de este proceso y avanza la posición común."""
        if batch_size < 1:
            raise ValueError(f"batch_size debe ser >= 1, se recibió: {batch_size}")
        positions = self._position + self.rank + self.world_size * np.arange(batch_size)
        epochs, offsets = np.divmod(positions, self.num_windows)
        indices = np.empty(batch_size, dtype=np.int64)
        for epoch in np.unique(epochs):  # un lote puede cruzar de una época a la siguiente
            selected = epochs == epoch
            indices[selected] = self._order(int(epoch))[offsets[selected]]
        self._position += batch_size * self.world_size
        return indices

    def state_dict(self) -> dict[str, int]:
        """Estado serializable, igual en todos los procesos."""
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "permutation_seed": self.seed,
            "num_windows": self.num_windows,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restaura la posición; falla si el corpus o `seq_len` no son los mismos."""
        if int(state["num_windows"]) != self.num_windows:
            raise ValueError(
                f"El checkpoint recorría {state['num_windows']} ventanas y el corpus actual tiene "
                f"{self.num_windows}: no se puede reanudar con otros datos u otro seq_len."
            )
        self.seed = int(state["permutation_seed"])
        self._position = int(state["epoch"]) * self.num_windows + int(state["cursor"])
        self._cached_epoch = -1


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

    @property
    def num_windows(self) -> int:
        """Ventanas completas de `seq_len` tokens que no se solapan."""
        return (self._num_tokens - 1) // self.seq_len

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

    def get_windows(
        self, indices: np.ndarray, *, pin_memory: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Construye un lote a partir de índices de ventana (`0..num_windows - 1`)."""
        return self.get_batch_at_starts(indices * self.seq_len, pin_memory=pin_memory)

    def get_batch_at_starts(
        self, starts: np.ndarray, *, pin_memory: bool = False
    ) -> tuple[Tensor, Tensor]:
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
        if pin_memory:
            x, y = x.pin_memory(), y.pin_memory()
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
