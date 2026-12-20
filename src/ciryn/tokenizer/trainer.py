"""Entrenamiento reproducible y guardado atómico de CIRYN-Tok-v1 (Byte-Level BPE y Unigram)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenizers import Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers.models import BPE, Unigram
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import ByteLevel, Metaspace, Sequence, Split
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.trainers import BpeTrainer, UnigramTrainer

from ciryn.config.schema import TokenizerConfig


def compute_file_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 hexadecimal de un archivo."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_special_token_ids(tokenizer: Tokenizer, special_tokens: tuple[str, ...]) -> None:
    """Asegura que los tokens especiales ocupan exactamente los IDs 0..N-1."""
    for expected_id, token in enumerate(special_tokens):
        actual_id = tokenizer.token_to_id(token)
        if actual_id != expected_id:
            raise RuntimeError(
                f"Contrato de token especial roto para {token!r}: "
                f"esperado ID {expected_id}, obtenido {actual_id}."
            )


def train_bpe_tokenizer(
    text_iterator: Iterable[str],
    cfg: TokenizerConfig,
    *,
    vocab_size_override: int | None = None,
    min_frequency_override: int | None = None,
) -> Tokenizer:
    """Entrena un tokenizador Byte-Level BPE propio (NFC + regex Unicode + 0 UNK)."""
    target_vocab = vocab_size_override if vocab_size_override is not None else cfg.vocab_size
    min_freq = min_frequency_override if min_frequency_override is not None else cfg.min_frequency

    tokenizer = Tokenizer(BPE())
    tokenizer.normalizer = NFC()
    tokenizer.pre_tokenizer = Sequence(
        [
            Split(pattern=Regex(cfg.pretokenizer_regex), behavior="isolated"),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=target_vocab,
        min_frequency=min_freq,
        special_tokens=list(cfg.special_tokens),
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(text_iterator, trainer=trainer)
    _verify_special_token_ids(tokenizer, cfg.special_tokens)
    return tokenizer


def train_unigram_baseline(
    text_iterator: Iterable[str],
    cfg: TokenizerConfig,
    *,
    vocab_size_override: int | None = None,
) -> tuple[Tokenizer, int]:
    """Entrena un candidato Unigram LM (Act. 2.5 opcional) sobre la misma muestra."""
    target_vocab = vocab_size_override if vocab_size_override is not None else cfg.vocab_size
    unk_token = "<|unk|>"
    specials = list(cfg.special_tokens) + [unk_token]

    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = NFC()
    tokenizer.pre_tokenizer = Metaspace()
    tokenizer.decoder = MetaspaceDecoder()

    trainer = UnigramTrainer(
        vocab_size=target_vocab,
        special_tokens=specials,
        unk_token=unk_token,
        shrinking_factor=0.75,
        max_piece_length=16,
        n_sub_iterations=2,
        show_progress=False,
    )
    tokenizer.train_from_iterator(text_iterator, trainer=trainer)
    unk_id = tokenizer.token_to_id(unk_token)
    if unk_id is None:
        raise RuntimeError("El tokenizador Unigram no registró el token <|unk|>.")
    return tokenizer, int(unk_id)


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def save_tokenizer_artifacts(
    tokenizer: Tokenizer,
    cfg: TokenizerConfig,
    artifact_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, str]:
    """Guarda atómicamente `tokenizer.json`, `tokenizer_meta.json` y `checksums.json`."""
    artifact_dir.mkdir(parents=True, exist_ok=True)

    tok_path = artifact_dir / "tokenizer.json"
    tok_tmp = artifact_dir / "tokenizer.json.tmp"
    tokenizer.save(str(tok_tmp), pretty=False)
    tok_tmp.replace(tok_path)

    special_map: dict[str, int] = {}
    for tok in cfg.special_tokens:
        tid = tokenizer.token_to_id(tok)
        if tid is None:
            raise RuntimeError(f"Token especial ausente al guardar: {tok!r}")
        special_map[tok] = int(tid)
    meta_payload = {
        **metadata,
        "name": cfg.name,
        "version": cfg.version,
        "algorithm": cfg.algorithm,
        "normalization": cfg.normalization,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": special_map,
    }
    meta_path = artifact_dir / "tokenizer_meta.json"
    _atomic_write_text(meta_path, json.dumps(meta_payload, indent=2, ensure_ascii=False))

    checksums = {
        "tokenizer.json": compute_file_sha256(tok_path),
        "tokenizer_meta.json": compute_file_sha256(meta_path),
    }
    checksum_path = artifact_dir / "checksums.json"
    _atomic_write_text(checksum_path, json.dumps(checksums, indent=2, ensure_ascii=False))
    return checksums
