"""Wrapper de producción/entrenamiento para `CIRYN-Tok-v1` con verificación SHA-256 y ChatML."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from ciryn.tokenizer.trainer import compute_file_sha256
from ciryn.utils.integrity import verify_file_sha256

VALID_CHAT_ROLES = frozenset({"system", "user", "assistant"})


class CIRYNTokenizer:
    """Interfaz tipada sobre el artefacto congelado `CIRYN-Tok-v1`."""

    def __init__(self, tokenizer: Tokenizer, metadata: dict[str, Any]) -> None:
        self._tokenizer = tokenizer
        self.metadata = dict(metadata)
        self._special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in metadata.get("special_tokens", {}).items()
        }
        for required in (
            "<|pad|>",
            "<|bos|>",
            "<|eos|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
        ):
            tid = self._tokenizer.token_to_id(required)
            if tid is None:
                raise ValueError(f"Token especial obligatorio ausente: {required}")
            self._special_tokens[required] = int(tid)

    @classmethod
    def from_dir(cls, artifact_dir: Path, *, verify_checksum: bool = True) -> CIRYNTokenizer:
        """Carga `CIRYN-Tok-v1` desde un directorio validando integridad SHA-256."""
        tok_path = artifact_dir / "tokenizer.json"
        meta_path = artifact_dir / "tokenizer_meta.json"
        checksum_path = artifact_dir / "checksums.json"

        if not tok_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Artefactos del tokenizador incompletos en {artifact_dir}"
            )

        if verify_checksum:
            if not checksum_path.exists():
                raise FileNotFoundError(f"Falta checksums.json en {artifact_dir}")
            expected: dict[str, str] = json.loads(checksum_path.read_text(encoding="utf-8"))
            for filename, expected_hash in expected.items():
                target = artifact_dir / filename
                if not target.exists():
                    raise FileNotFoundError(f"Archivo listado en checksums ausente: {target}")
                if not verify_file_sha256(target, expected_hash):
                    raise ValueError(
                        f"Corrupción detectada en {filename}: "
                        f"esperado {expected_hash}, obtenido {compute_file_sha256(target)}."
                    )

        tokenizer = Tokenizer.from_file(str(tok_path))
        metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(tokenizer=tokenizer, metadata=metadata)

    @property
    def raw(self) -> Tokenizer:
        """Acceso de solo lectura al objeto `tokenizers.Tokenizer` subyacente."""
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return self._special_tokens["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self._special_tokens["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self._special_tokens["<|eos|>"]

    @property
    def im_start_id(self) -> int:
        return self._special_tokens["<|im_start|>"]

    @property
    def im_end_id(self) -> int:
        return self._special_tokens["<|im_end|>"]

    @property
    def system_id(self) -> int:
        return self._special_tokens["<|system|>"]

    @property
    def user_id(self) -> int:
        return self._special_tokens["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return self._special_tokens["<|assistant|>"]

    @property
    def special_token_ids(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Codifica una cadena UTF-8 a lista de IDs enteros."""
        ids = [int(i) for i in self._tokenizer.encode(text, add_special_tokens=False).ids]
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        """Codifica un lote de textos aprovechando paralelismo Rust de `tokenizers`."""
        encoded = self._tokenizer.encode_batch(list(texts), add_special_tokens=False)
        out: list[list[int]] = []
        for item in encoded:
            ids = [int(i) for i in item.ids]
            if add_bos:
                ids = [self.bos_id, *ids]
            if add_eos:
                ids = [*ids, self.eos_id]
            out.append(ids)
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decodifica una secuencia de IDs a texto UTF-8."""
        return str(self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def format_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool = False,
    ) -> str:
        """Serializa una conversación al formato `CIRYN ChatML v1`."""
        if not messages:
            raise ValueError("La lista de mensajes no puede estar vacía.")
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "").strip().lower()
            if role not in VALID_CHAT_ROLES:
                raise ValueError(
                    f"Rol conversacional inválido: {role!r}. Válidos: {sorted(VALID_CHAT_ROLES)}"
                )
            content = msg.get("content")
            if not isinstance(content, str):
                raise ValueError("El campo 'content' de cada mensaje debe ser una cadena.")
            parts.append(f"<|im_start|><|{role}|>\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|><|assistant|>\n")
        return "".join(parts)
