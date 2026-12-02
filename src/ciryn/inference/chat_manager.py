"""Gestión de historial conversacional ChatML v1 con recorte seguro <= max_seq_len."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ciryn.tokenizer.wrapper import CIRYNTokenizer

ChatRole = Literal["system", "user", "assistant"]

RAG_CONTEXT_OPEN_ES = "[Contexto local]"
RAG_CONTEXT_CLOSE_ES = "[/Contexto local]"
RAG_CONTEXT_OPEN_EN = "[Local context]"
RAG_CONTEXT_CLOSE_EN = "[/Local context]"


def format_rag_context_prompt(
    question: str,
    context: str,
    *,
    language: Literal["es", "en"] = "es",
) -> str:
    """Formatea un turno de usuario con contexto RAG canónico compartido (Fases 14 y 15).

    Mantiene delimitadores idénticos entre entrenamiento SFT v2, evaluación
    `CIRYN-Eval-Factual-RAG-v1` e inyección en vivo del Mini-RAG SQLite FTS5/BM25.
    """
    clean_q = question.strip()
    clean_ctx = context.strip()
    if not clean_q:
        raise ValueError("La pregunta para format_rag_context_prompt no puede estar vacía.")
    if not clean_ctx:
        return clean_q
    if language == "en":
        return (
            f"{RAG_CONTEXT_OPEN_EN}\n{clean_ctx}\n{RAG_CONTEXT_CLOSE_EN}\n\n"
            f"Question: {clean_q}"
        )
    return (
        f"{RAG_CONTEXT_OPEN_ES}\n{clean_ctx}\n{RAG_CONTEXT_CLOSE_ES}\n\n"
        f"Pregunta: {clean_q}"
    )


@dataclass(frozen=True)
class ChatTurn:
    """Un turno inmutable en una conversación ChatML."""

    role: ChatRole
    content: str


@dataclass(frozen=True)
class PreparedPrompt:
    """Prompt ChatML validado y recortado dentro del presupuesto exacto de `max_seq_len`."""

    prompt_text: str
    prompt_ids: list[int]
    effective_max_new_tokens: int
    kept_messages: tuple[ChatTurn, ...]
    truncated_turns: int
    user_message_truncated: bool


class ChatContextManager:
    """Construye prompts `CIRYN ChatML v1` preservando siempre `system` y el turno actual."""

    def __init__(
        self,
        tokenizer: CIRYNTokenizer,
        *,
        max_seq_len: int,
        system_prompt_es: str,
        system_prompt_en: str,
        min_generation_tokens: int = 16,
    ) -> None:
        if max_seq_len < 32:
            raise ValueError(f"max_seq_len debe ser >= 32, se recibió: {max_seq_len}")
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.system_prompt_es = system_prompt_es.strip()
        self.system_prompt_en = system_prompt_en.strip()
        self.min_generation_tokens = min(min_generation_tokens, max_seq_len // 4)

    def default_system_prompt(self, language: Literal["es", "en"] = "es") -> str:
        return self.system_prompt_es if language == "es" else self.system_prompt_en

    def _encode_messages(self, turns: Sequence[ChatTurn]) -> tuple[str, list[int]]:
        raw = [{"role": t.role, "content": t.content} for t in turns]
        text = self.tokenizer.format_chat(raw, add_generation_prompt=True)
        return text, self.tokenizer.encode(text)

    def prepare(
        self,
        messages: Sequence[ChatTurn],
        *,
        max_new_tokens: int,
        language: Literal["es", "en"] = "es",
    ) -> PreparedPrompt:
        """Formatea y recorta historial antiguo sin superar `max_seq_len` (mitiga R9.1)."""
        if not messages:
            raise ValueError("Se requiere al menos un mensaje de usuario.")

        cleaned: list[ChatTurn] = []
        for msg in messages:
            txt = msg.content.strip()
            if not txt:
                raise ValueError(f"Mensaje vacío no permitido para rol '{msg.role}'.")
            cleaned.append(ChatTurn(role=msg.role, content=txt))

        if cleaned[-1].role != "user":
            raise ValueError("El último mensaje de la conversación debe pertenecer al rol 'user'.")

        if cleaned[0].role == "system":
            sys_turn = cleaned[0]
            history = [m for m in cleaned[1:] if m.role != "system"]
        else:
            sys_turn = ChatTurn(role="system", content=self.default_system_prompt(language))
            history = [m for m in cleaned if m.role != "system"]

        if not history or history[-1].role != "user":
            raise ValueError("La conversación debe contener al menos un turno 'user'.")

        # Reservar espacio razonable para la respuesta del asistente sin estrangular el prompt
        desired_new = min(max_new_tokens, self.max_seq_len - 1)
        prompt_budget = max(self.max_seq_len - desired_new, self.min_generation_tokens * 2)
        if prompt_budget >= self.max_seq_len:
            prompt_budget = self.max_seq_len - self.min_generation_tokens

        kept_history = list(history)
        truncated_turns = 0

        prompt_text, prompt_ids = self._encode_messages([sys_turn, *kept_history])
        # Recortar primero los turnos más antiguos (en pares user+assistant cuando es posible)
        while len(prompt_ids) > prompt_budget and len(kept_history) > 1:
            if (
                len(kept_history) >= 3
                and kept_history[0].role == "user"
                and kept_history[1].role == "assistant"
            ):
                kept_history = kept_history[2:]
                truncated_turns += 2
            else:
                kept_history = kept_history[1:]
                truncated_turns += 1
            prompt_text, prompt_ids = self._encode_messages([sys_turn, *kept_history])

        user_truncated = False
        hard_prompt_limit = self.max_seq_len - self.min_generation_tokens
        if len(prompt_ids) > hard_prompt_limit:
            # Recortar únicamente el contenido del último mensaje de usuario conservando ChatML
            last_user = kept_history[-1]
            shell_ids = self._encode_messages(
                [sys_turn, ChatTurn(role="user", content="")]
            )[1]
            allowed_user_tokens = max(1, hard_prompt_limit - len(shell_ids))
            user_toks = self.tokenizer.encode(last_user.content)
            trimmed_content = self.tokenizer.decode(
                user_toks[-allowed_user_tokens:], skip_special_tokens=True
            ).strip()
            if not trimmed_content:
                trimmed_content = last_user.content[-32:]
            kept_history = [ChatTurn(role="user", content=trimmed_content)]
            user_truncated = True
            prompt_text, prompt_ids = self._encode_messages([sys_turn, *kept_history])

        # Ajuste final estricto de seguridad
        if len(prompt_ids) >= self.max_seq_len:
            prompt_ids = prompt_ids[-(self.max_seq_len - 1) :]
            user_truncated = True

        effective_max_new = min(max_new_tokens, max(1, self.max_seq_len - len(prompt_ids)))
        return PreparedPrompt(
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            effective_max_new_tokens=effective_max_new,
            kept_messages=(sys_turn, *kept_history),
            truncated_turns=truncated_turns,
            user_message_truncated=user_truncated,
        )
