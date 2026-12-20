"""Dataset conversacional SFT (`CIRYN ChatML v1`) con enmascaramiento estricto `-100`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ciryn.tokenizer.wrapper import CIRYNTokenizer

IGNORE_INDEX = -100

# Repeticiones base por categoría curada (sft_v2). La categoría `identity` se controla
# desde el YAML (`sft.identity_repeat_factor`); el resto permanece fijo.
CATEGORY_REPEAT_BASE: dict[str, int] = {
    "language_switch": 6,
    "context_memory": 10,
    "multi_turn": 6,
    "ambiguous": 4,
    "nonsense": 4,
    "simple_instructions": 4,
    "simple_qa": 4,
}
DEFAULT_CATEGORY_REPEAT = 2


def identity_repeat_count(category: str, identity_repeat_factor: int, *, polish: bool) -> int:
    """Repeticiones de una ficha curada: `identity` usa el factor del YAML; el perfil
    `polish` lo reduce al 70 % con mínimo 2."""
    if identity_repeat_factor < 1:
        raise ValueError("identity_repeat_factor debe ser >= 1")
    base = (
        identity_repeat_factor
        if category == "identity"
        else CATEGORY_REPEAT_BASE.get(category, DEFAULT_CATEGORY_REPEAT)
    )
    return max(2, round(base * 0.7)) if polish else base


@dataclass(frozen=True)
class EncodedChatExample:
    """Conversación tokenizada con etiquetas enmascaradas (`-100` fuera de `<|assistant|>`)."""

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    language: str
    source: str
    num_supervised_tokens: int
    turns_kept: int


def _encode_single_turn(
    role: str,
    content: str,
    tokenizer: CIRYNTokenizer,
    *,
    include_trailing_newline: bool,
) -> tuple[list[int], list[int]]:
    """Codifica un turno ChatML devolviendo `(token_ids, labels)`."""
    role_clean = role.strip().lower()
    role_map = {
        "system": tokenizer.system_id,
        "user": tokenizer.user_id,
        "assistant": tokenizer.assistant_id,
    }
    if role_clean not in role_map:
        raise ValueError(f"Rol conversacional inválido: {role!r}")

    nl_ids = tokenizer.encode("\n")
    header_ids = [tokenizer.im_start_id, role_map[role_clean], *nl_ids]
    body_ids = tokenizer.encode(content)
    tail_ids = [*nl_ids] if include_trailing_newline else []

    if role_clean == "assistant":
        # Cabecera enmascarada (-100); contenido + <|im_end|> con gradiente activo; \n final en -100
        ids = [*header_ids, *body_ids, tokenizer.im_end_id, *tail_ids]
        labels = [
            *([IGNORE_INDEX] * len(header_ids)),
            *body_ids,
            tokenizer.im_end_id,
            *([IGNORE_INDEX] * len(tail_ids)),
        ]
        return ids, labels

    # system / user: 100% enmascarado en -100
    ids = [*header_ids, *body_ids, tokenizer.im_end_id, *nl_ids]
    labels = [IGNORE_INDEX] * len(ids)
    return ids, labels


def encode_chat_example(
    messages: Sequence[Mapping[str, str]],
    tokenizer: CIRYNTokenizer,
    *,
    max_seq_len: int = 512,
    language: str = "es",
    source: str = "unknown",
    min_supervised_tokens: int = 2,
) -> EncodedChatExample | None:
    """Codifica una conversación ChatML respetando truncamiento seguro por turnos completos.

    Reglas críticas (PLAN_FASE_08 §13):
    - Nunca parte un token especial ni omite `<|im_end|>` del turno `<|assistant|>`.
    - Si una conversación multi-turno supera `max_seq_len`, descarta pares `(user, assistant)`
      finales completos hasta caber íntegramente.
    - Si ni siquiera el primer intercambio `(system?, user, assistant)` cabe en `max_seq_len`,
      devuelve `None` para evitar entrenar respuestas truncadas.
    """
    if not messages:
        return None

    clean_msgs = [
        {"role": str(m["role"]).strip().lower(), "content": str(m["content"])}
        for m in messages
    ]

    # Separar mensaje de sistema opcional + bloques de pares (user -> assistant)
    sys_msg: dict[str, str] | None = None
    start_idx = 0
    if clean_msgs[0]["role"] == "system":
        sys_msg = clean_msgs[0]
        start_idx = 1

    # Agrupar pares completos (user, assistant)
    pairs: list[tuple[dict[str, str], dict[str, str]]] = []
    i = start_idx
    while i + 1 < len(clean_msgs):
        m_u = clean_msgs[i]
        m_a = clean_msgs[i + 1]
        if m_u["role"] == "user" and m_a["role"] == "assistant":
            if m_u["content"].strip() and m_a["content"].strip():
                pairs.append((m_u, m_a))
            i += 2
        else:
            break

    if not pairs:
        return None

    # Construir conservando la mayor cantidad de pares completos que quepan en <= max_seq_len
    base_ids: list[int] = []
    base_labels: list[int] = []
    if sys_msg is not None:
        s_ids, s_lbl = _encode_single_turn(
            "system",
            sys_msg["content"],
            tokenizer,
            include_trailing_newline=True,
        )
        base_ids.extend(s_ids)
        base_labels.extend(s_lbl)

    # Probar desde todos los pares hacia abajo hasta encontrar el prefijo completo que quepa
    for keep_n in range(len(pairs), 0, -1):
        cand_ids = list(base_ids)
        cand_labels = list(base_labels)
        for pair_idx in range(keep_n):
            u_msg, a_msg = pairs[pair_idx]
            u_ids, u_lbl = _encode_single_turn(
                "user",
                u_msg["content"],
                tokenizer,
                include_trailing_newline=True,
            )
            is_last = pair_idx == keep_n - 1
            a_ids, a_lbl = _encode_single_turn(
                "assistant",
                a_msg["content"],
                tokenizer,
                include_trailing_newline=not is_last,
            )
            cand_ids.extend(u_ids)
            cand_labels.extend(u_lbl)
            cand_ids.extend(a_ids)
            cand_labels.extend(a_lbl)

        if len(cand_ids) <= max_seq_len:
            supervised = sum(1 for lbl in cand_labels[1:] if lbl != IGNORE_INDEX)
            if supervised < min_supervised_tokens:
                return None
            return EncodedChatExample(
                input_ids=tuple(cand_ids),
                labels=tuple(cand_labels),
                language=language,
                source=source,
                num_supervised_tokens=supervised,
                turns_kept=keep_n,
            )

    return None


class SFTDataset:
    """Dataset en memoria de conversaciones pre-tokenizadas con máscara `-100`."""

    def __init__(
        self,
        examples: Sequence[EncodedChatExample],
        *,
        pad_id: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        if not examples:
            raise ValueError("SFTDataset requiere al menos un ejemplo válido.")
        self._examples: tuple[EncodedChatExample, ...] = tuple(examples)
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path,
        tokenizer: CIRYNTokenizer,
        *,
        max_seq_len: int = 512,
        min_supervised_tokens: int = 2,
    ) -> SFTDataset:
        """Carga y pre-codifica un archivo JSONL de conversaciones SFT."""
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Archivo SFT no encontrado: {jsonl_path}")
        encoded: list[EncodedChatExample] = []
        with jsonl_path.open("r", encoding="utf-8", newline="\n") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec: dict[str, Any] = json.loads(line)
                ex = encode_chat_example(
                    rec["messages"],
                    tokenizer,
                    max_seq_len=max_seq_len,
                    language=str(rec.get("language", "es")),
                    source=str(rec.get("source", "unknown")),
                    min_supervised_tokens=min_supervised_tokens,
                )
                if ex is not None:
                    encoded.append(ex)
        return cls(encoded, pad_id=tokenizer.pad_id, max_seq_len=max_seq_len)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> EncodedChatExample:
        return self._examples[index]

    @property
    def total_tokens(self) -> int:
        return sum(len(ex.input_ids) for ex in self._examples)

    @property
    def total_supervised_tokens(self) -> int:
        return sum(ex.num_supervised_tokens for ex in self._examples)


def collate_sft_batch(
    examples: Sequence[EncodedChatExample],
    *,
    pad_id: int = 0,
    max_seq_len: int = 512,
    pad_multiple: int = 8,
) -> tuple[Tensor, Tensor]:
    """Empaqueta un micro-batch `(x, y)` desplazado en 1 token con padding dinámico alineado."""
    if not examples:
        raise ValueError("collate_sft_batch recibió un lote vacío.")

    max_shifted = max(len(ex.input_ids) - 1 for ex in examples)
    if max_shifted < 1:
        raise ValueError("Cada ejemplo SFT debe tener al menos 2 tokens.")

    if pad_multiple > 1:
        padded_len = ((max_shifted + pad_multiple - 1) // pad_multiple) * pad_multiple
        padded_len = min(max_seq_len, padded_len)
    else:
        padded_len = min(max_seq_len, max_shifted)

    bsz = len(examples)
    x = torch.full((bsz, padded_len), pad_id, dtype=torch.long)
    y = torch.full((bsz, padded_len), IGNORE_INDEX, dtype=torch.long)

    for row, ex in enumerate(examples):
        seq_len = min(len(ex.input_ids) - 1, padded_len)
        x[row, :seq_len] = torch.tensor(ex.input_ids[:seq_len], dtype=torch.long)
        y[row, :seq_len] = torch.tensor(ex.labels[1 : seq_len + 1], dtype=torch.long)

    return x, y
