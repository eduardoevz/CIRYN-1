"""Deduplicación en dos niveles: exacta (SHA-256) y aproximada (MinHash LSH vectorizado)."""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Hashable
from typing import Any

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


def _hash_shingles(shingles: list[bytes]) -> set[int]:
    """Reduce cada shingle a un hash de 64 bits para no retener su texto."""
    return {int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little") for s in shingles}


class DocumentDeduplicator:
    """Deduplicador incremental en memoria acotada (exacta + MinHash LSH por idioma)."""

    def __init__(self, cfg: DataDedupConfig) -> None:
        datasketch = import_data_extra("datasketch", feature="La deduplicación MinHash")
        self._minhash_cls = datasketch.MinHash
        self._lean_minhash_cls = datasketch.LeanMinHash
        self._cfg = cfg
        # Firmas de los documentos aceptados; solo se llena la del modo configurado.
        self._minhashes: dict[Hashable, object] = {}
        self._shingle_hashes: dict[Hashable, array[int]] = {}
        self.lsh_false_positives_avoided = 0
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
            mode = self._cfg.verify_similarity
            hashed = _hash_shingles(shingles) if mode == "exact" else set()
            candidates = self._lsh.query(mh)
            if candidates:
                if self._is_confirmed(candidates, mh, hashed):
                    self._exact_hashes.add(digest)
                    return True, "near_dup"
                self.lsh_false_positives_avoided += 1
            self._lsh.insert(doc_id, mh)
            if mode == "minhash":
                self._minhashes[doc_id] = self._lean_minhash_cls(mh)
            elif mode == "exact":
                self._shingle_hashes[doc_id] = array("Q", hashed)

        self._exact_hashes.add(digest)
        return False, None

    def _is_confirmed(self, candidates: list[Hashable], mh: Any, hashed: set[int]) -> bool:
        """Indica si algún candidato de LSH alcanza el umbral según `verify_similarity`."""
        threshold = self._cfg.minhash_threshold
        if self._cfg.verify_similarity == "minhash":
            return any(mh.jaccard(self._minhashes[c]) >= threshold for c in candidates)
        if self._cfg.verify_similarity == "exact":
            for candidate in candidates:
                other = self._shingle_hashes[candidate]
                shared = len(hashed.intersection(other))
                if shared / (len(hashed) + len(other) - shared) >= threshold:
                    return True
            return False
        return True
