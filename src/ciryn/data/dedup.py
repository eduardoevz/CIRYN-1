"""Deduplicación en dos niveles: exacta (SHA-256) y aproximada (MinHash LSH vectorizado)."""

from __future__ import annotations

import hashlib

from ciryn._optional import import_data_extra
from ciryn.config.schema import DataDedupConfig


def canonical_doc_hash(text: str) -> str:
    """Devuelve SHA-256 hexadecimal del texto normalizado en minúsculas y espacios simples."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _build_word_shingles(text: str, *, ngram_size: int, max_shingles: int) -> list[bytes]:
    words = text.lower().split()
    if len(words) < ngram_size:
        return [" ".join(words).encode("utf-8")] if words else []
    limit = min(len(words) - ngram_size + 1, max_shingles)
    return [" ".join(words[i : i + ngram_size]).encode("utf-8") for i in range(limit)]


class DocumentDeduplicator:
    """Deduplicador incremental en memoria acotada (exacta + MinHash LSH por idioma)."""

    def __init__(self, cfg: DataDedupConfig) -> None:
        datasketch = import_data_extra("datasketch", feature="La deduplicación MinHash")
        self._minhash_cls = datasketch.MinHash
        self._cfg = cfg
        self._exact_hashes: set[bytes] = set()
        self._lsh = datasketch.MinHashLSH(
            threshold=cfg.minhash_threshold,
            num_perm=cfg.minhash_num_perm,
        )

    def is_duplicate_and_add(self, doc_id: str, text: str) -> tuple[bool, str | None]:
        """Comprueba duplicado exacto o casi-duplicado MinHash; si es único, lo registra."""
        normalized = " ".join(text.lower().split())
        digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).digest()
        if digest in self._exact_hashes:
            return True, "exact_dup"

        shingles = _build_word_shingles(
            normalized,
            ngram_size=self._cfg.minhash_ngram_size,
            max_shingles=self._cfg.minhash_max_shingles_per_doc,
        )
        if shingles:
            mh = self._minhash_cls(num_perm=self._cfg.minhash_num_perm)
            mh.update_batch(shingles)
            if self._lsh.query(mh):
                self._exact_hashes.add(digest)
                return True, "near_dup"
            self._lsh.insert(doc_id, mh)

        self._exact_hashes.add(digest)
        return False, None
