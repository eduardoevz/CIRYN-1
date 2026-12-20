"""Motor autoregresivo local CIRYN-1 con KV-cache, `inference_mode` y streaming UTF-8 seguro."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

from ciryn.inference.chat_manager import (
    RAG_CONTEXT_OPEN_EN,
    RAG_CONTEXT_OPEN_ES,
    ChatContextManager,
    ChatTurn,
)
from ciryn.inference.loader import LoadedReleaseInfo
from ciryn.inference.sampling import (
    GenerationParams,
    apply_no_repeat_ngram_filter,
    apply_repetition_penalty,
    sample_next_token,
)
from ciryn.model.attention import KVCache
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer

FinishReason = Literal["im_end", "eos", "length", "aborted"]


@dataclass(frozen=True)
class StreamChunk:
    """Evento incremental de generación token a token."""

    token_id: int | None
    text_delta: str
    index: int
    is_final: bool
    finish_reason: FinishReason | None
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    elapsed_seconds: float
    tokens_per_sec: float
    truncated_turns: int = 0
    user_message_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    """Resultado consolidado de una generación completa."""

    reply: str
    token_ids: list[int]
    finish_reason: FinishReason
    prompt_tokens: int
    generated_tokens: int
    truncated_turns: int
    user_message_truncated: bool
    ttft_ms: float
    elapsed_seconds: float
    tokens_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _IncrementalUTF8Decoder:
    """Decodificador incremental libre de `\ufffd` para BPE a nivel de bytes (`CIRYN-Tok-v1`)."""

    def __init__(self, tokenizer: CIRYNTokenizer) -> None:
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._emitted_text: str = ""

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        decoded = self._tokenizer.decode(self._ids, skip_special_tokens=True)
        # Retener fragmentos UTF-8 incompletos al final hasta que llegue el siguiente token
        safe = decoded.rstrip("\ufffd")
        if len(safe) > len(self._emitted_text) and safe.startswith(self._emitted_text):
            delta = safe[len(self._emitted_text) :]
            self._emitted_text = safe
            return delta
        if safe != self._emitted_text and not self._emitted_text:
            self._emitted_text = safe
            return safe
        return ""

    def flush(self) -> str:
        decoded = self._tokenizer.decode(self._ids, skip_special_tokens=True)
        if len(decoded) > len(self._emitted_text) and decoded.startswith(self._emitted_text):
            delta = decoded[len(self._emitted_text) :]
            self._emitted_text = decoded
            return delta
        return ""

    @property
    def full_text(self) -> str:
        return self._tokenizer.decode(self._ids, skip_special_tokens=True)


class CIRYNGenerator:
    """Motor de inferencia local agnóstico a CLI y API (Regla 7)."""

    def __init__(
        self,
        model: CIRYNTransformer,
        tokenizer: CIRYNTokenizer,
        info: LoadedReleaseInfo,
        *,
        system_prompt_es: str,
        system_prompt_en: str,
        use_prefix_cache: bool = True,
        max_prefix_cache_entries: int = 4,
    ) -> None:
        self.model = model
        self.model.eval()
        self._device = next(model.parameters()).device
        self.tokenizer = tokenizer
        self.info = info
        self.use_prefix_cache = use_prefix_cache
        self._max_prefix_cache_entries = max(1, max_prefix_cache_entries)
        self._prefix_kv_cache: dict[tuple[int, ...], tuple[KVCache, ...]] = {}
        self._prefix_cache_lock = threading.Lock()
        self.chat_manager = ChatContextManager(
            tokenizer,
            max_seq_len=model.config.max_seq_len,
            system_prompt_es=system_prompt_es,
            system_prompt_en=system_prompt_en,
        )

    @property
    def prefix_cache_size(self) -> int:
        with self._prefix_cache_lock:
            return len(self._prefix_kv_cache)

    def clear_prefix_cache(self) -> None:
        with self._prefix_cache_lock:
            self._prefix_kv_cache.clear()

    def _encode_system_prefix(self, system_content: str) -> tuple[int, ...]:
        text = self.tokenizer.format_chat(
            [{"role": "system", "content": system_content.strip()}],
            add_generation_prompt=False,
        )
        return tuple(self.tokenizer.encode(text))

    def _lookup_prefix_kv(self, prefix_key: tuple[int, ...]) -> tuple[KVCache, ...] | None:
        with self._prefix_cache_lock:
            return self._prefix_kv_cache.get(prefix_key)

    def _store_prefix_kv(
        self, prefix_key: tuple[int, ...], kv: tuple[KVCache, ...]
    ) -> tuple[KVCache, ...]:
        with self._prefix_cache_lock:
            if (
                prefix_key not in self._prefix_kv_cache
                and len(self._prefix_kv_cache) >= self._max_prefix_cache_entries
            ):
                oldest_key = next(iter(self._prefix_kv_cache))
                del self._prefix_kv_cache[oldest_key]
            self._prefix_kv_cache[prefix_key] = kv
            return kv

    def _get_or_compute_prefix_kv(self, prefix_key: tuple[int, ...]) -> tuple[KVCache, ...]:
        cached = self._lookup_prefix_kv(prefix_key)
        if cached is not None:
            return cached

        with torch.inference_mode():
            inp = torch.tensor([list(prefix_key)], dtype=torch.long, device=self._device)
            out = self.model(inp, use_cache=True)
            assert out.past_key_values is not None
            computed: tuple[KVCache, ...] = tuple(out.past_key_values)
        return self._store_prefix_kv(prefix_key, computed)

    def warm_system_prefix_cache(self) -> dict[str, int]:
        """Precalcula el KV-cache de los prompts de sistema ES y EN para reducir TTFT."""
        if not self.use_prefix_cache:
            return {}
        warmed: dict[str, int] = {}
        for lang_code, sys_txt in (
            ("es", self.chat_manager.system_prompt_es),
            ("en", self.chat_manager.system_prompt_en),
        ):
            prefix_key = self._encode_system_prefix(sys_txt)
            if 0 < len(prefix_key) < self.model.config.max_seq_len:
                self._get_or_compute_prefix_kv(prefix_key)
                warmed[lang_code] = len(prefix_key)
        return warmed

    def _select_next_token(
        self,
        logits_1d: torch.Tensor,
        *,
        context_ids: Sequence[int],
        generated_ids: Sequence[int],
        params: GenerationParams,
        rng: torch.Generator | None,
        penalize_prompt: bool = True,
    ) -> int:
        penalty_ids = context_ids if penalize_prompt else generated_ids
        logits = apply_repetition_penalty(logits_1d, penalty_ids, params.repetition_penalty)
        if params.no_repeat_ngram_size >= 2:
            logits = apply_no_repeat_ngram_filter(
                logits, generated_ids, params.no_repeat_ngram_size
            )
        return sample_next_token(
            logits,
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            min_p=params.min_p,
            generator=rng,
        )

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        params: GenerationParams,
        *,
        cancel_event: threading.Event | None = None,
        truncated_turns: int = 0,
        user_message_truncated: bool = False,
        prefix_ids: Sequence[int] | None = None,
        use_prefix_cache: bool | None = None,
        penalize_prompt: bool = True,
        assistant_prefix: str = "",
    ) -> Iterator[StreamChunk]:
        """Genera tokens en streaming bajo `torch.inference_mode()` con KV-cache y cancelación."""
        max_ctx = self.model.config.max_seq_len
        p_ids = list(prompt_ids) if prompt_ids else [self.tokenizer.bos_id]
        clean_asst_prefix = assistant_prefix.rstrip(" ")
        if clean_asst_prefix:
            pref_toks = self.tokenizer.encode(clean_asst_prefix)
            if len(p_ids) + len(pref_toks) < max_ctx:
                p_ids = p_ids + pref_toks
            else:
                clean_asst_prefix = ""
        if len(p_ids) >= max_ctx:
            p_ids = p_ids[-(max_ctx - 1) :]

        steps = min(params.max_new_tokens, max(0, max_ctx - len(p_ids)))
        rng: torch.Generator | None = None
        if params.seed is not None:
            rng = torch.Generator(device="cpu").manual_seed(int(params.seed))

        enable_prefix = self.use_prefix_cache if use_prefix_cache is None else use_prefix_cache
        prefix_key: tuple[int, ...] | None = None
        if enable_prefix and params.use_cache and prefix_ids:
            cand = tuple(int(x) for x in prefix_ids)
            if 0 < len(cand) < len(p_ids) and p_ids[: len(cand)] == list(cand):
                prefix_key = cand

        im_end_id = self.tokenizer.im_end_id
        eos_id = self.tokenizer.eos_id
        stop_ids = {im_end_id, eos_id}

        decoder = _IncrementalUTF8Decoder(self.tokenizer)
        context_ids = list(p_ids)
        generated_ids: list[int] = []
        finish_reason: FinishReason = "length"
        ttft_ms = 0.0
        t0 = time.perf_counter()

        if clean_asst_prefix:
            yield StreamChunk(
                token_id=None,
                text_delta=clean_asst_prefix,
                index=-1,
                is_final=False,
                finish_reason=None,
                prompt_tokens=len(p_ids),
                generated_tokens=0,
                ttft_ms=0.0,
                elapsed_seconds=0.0,
                tokens_per_sec=0.0,
                truncated_turns=truncated_turns,
                user_message_truncated=user_message_truncated,
            )

        with torch.inference_mode():
            past_kv = None
            for step_idx in range(steps):
                if cancel_event is not None and cancel_event.is_set():
                    finish_reason = "aborted"
                    break

                if params.use_cache:
                    if step_idx == 0:
                        if prefix_key is not None:
                            cached_kv = self._lookup_prefix_kv(prefix_key)
                            if cached_kv is not None:
                                suffix_ids = p_ids[len(prefix_key) :]
                                inp = torch.tensor(
                                    [suffix_ids], dtype=torch.long, device=self._device
                                )
                                out = self.model(inp, past_key_values=cached_kv, use_cache=True)
                            else:
                                # Prefill único en frío: extraer los primeros N tokens causales
                                inp = torch.tensor([p_ids], dtype=torch.long, device=self._device)
                                out = self.model(inp, use_cache=True)
                                if out.past_key_values is not None:
                                    n_pre = len(prefix_key)
                                    sliced: tuple[KVCache, ...] = tuple(
                                        (
                                            k[:, :, :n_pre, :].contiguous(),
                                            v[:, :, :n_pre, :].contiguous(),
                                        )
                                        for k, v in out.past_key_values
                                    )
                                    self._store_prefix_kv(prefix_key, sliced)
                        else:
                            inp = torch.tensor([p_ids], dtype=torch.long, device=self._device)
                            out = self.model(inp, use_cache=True)
                    else:
                        inp = torch.tensor(
                            [[generated_ids[-1]]], dtype=torch.long, device=self._device
                        )
                        out = self.model(inp, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                else:
                    inp = torch.tensor([context_ids], dtype=torch.long, device=self._device)
                    out = self.model(inp, use_cache=False)

                next_id = self._select_next_token(
                    out.logits[0, -1].cpu(),  # el muestreo y su semilla siempre van en CPU
                    context_ids=context_ids,
                    generated_ids=generated_ids,
                    params=params,
                    rng=rng,
                    penalize_prompt=penalize_prompt,
                )
                now = time.perf_counter()
                if step_idx == 0:
                    ttft_ms = (now - t0) * 1000.0

                generated_ids.append(next_id)
                context_ids.append(next_id)

                if next_id in stop_ids:
                    finish_reason = "im_end" if next_id == im_end_id else "eos"
                    break

                delta = decoder.push(next_id)
                elapsed = max(now - t0, 1e-9)
                yield StreamChunk(
                    token_id=next_id,
                    text_delta=delta,
                    index=step_idx,
                    is_final=False,
                    finish_reason=None,
                    prompt_tokens=len(p_ids),
                    generated_tokens=len(generated_ids),
                    ttft_ms=round(ttft_ms, 2),
                    elapsed_seconds=round(elapsed, 4),
                    tokens_per_sec=round(float(len(generated_ids)) / elapsed, 2),
                    truncated_turns=truncated_turns,
                    user_message_truncated=user_message_truncated,
                )

        tail = decoder.flush()
        elapsed_final = max(time.perf_counter() - t0, 1e-9)
        yield StreamChunk(
            token_id=None,
            text_delta=tail,
            index=len(generated_ids),
            is_final=True,
            finish_reason=finish_reason,
            prompt_tokens=len(p_ids),
            generated_tokens=len(generated_ids),
            ttft_ms=round(ttft_ms, 2),
            elapsed_seconds=round(elapsed_final, 4),
            tokens_per_sec=round(float(len(generated_ids)) / elapsed_final, 2),
            truncated_turns=truncated_turns,
            user_message_truncated=user_message_truncated,
        )

    def stream_chat(
        self,
        messages: Sequence[ChatTurn],
        params: GenerationParams,
        *,
        language: Literal["es", "en"] = "es",
        cancel_event: threading.Event | None = None,
        use_prefix_cache: bool | None = None,
        assistant_prefix: str = "",
    ) -> Iterator[StreamChunk]:
        """Prepara el contexto ChatML `<= max_seq_len` y emite tokens en streaming."""
        prepared = self.chat_manager.prepare(
            messages, max_new_tokens=params.max_new_tokens, language=language
        )
        eff_params = GenerationParams(
            max_new_tokens=prepared.effective_max_new_tokens,
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            min_p=params.min_p,
            repetition_penalty=params.repetition_penalty,
            no_repeat_ngram_size=params.no_repeat_ngram_size,
            seed=params.seed,
            use_cache=params.use_cache,
        )
        sys_prefix: tuple[int, ...] | None = None
        if prepared.kept_messages and prepared.kept_messages[0].role == "system":
            sys_prefix = self._encode_system_prefix(prepared.kept_messages[0].content)
        # Cuando existe `[Contexto local]` / `[Local context]`, no penalizar los tokens del
        # contexto de entrada con repetition_penalty para permitir copia extractiva fiel.
        last_content = prepared.kept_messages[-1].content if prepared.kept_messages else ""
        has_rag_block = (
            RAG_CONTEXT_OPEN_ES in last_content
            or RAG_CONTEXT_OPEN_EN in last_content
            or bool(assistant_prefix)
        )
        return self.stream_tokens(
            prepared.prompt_ids,
            eff_params,
            cancel_event=cancel_event,
            truncated_turns=prepared.truncated_turns,
            user_message_truncated=prepared.user_message_truncated,
            prefix_ids=sys_prefix,
            use_prefix_cache=use_prefix_cache,
            penalize_prompt=not has_rag_block,
            assistant_prefix=assistant_prefix,
        )

    def generate_chat(
        self,
        messages: Sequence[ChatTurn],
        params: GenerationParams,
        *,
        language: Literal["es", "en"] = "es",
        cancel_event: threading.Event | None = None,
        use_prefix_cache: bool | None = None,
        assistant_prefix: str = "",
    ) -> GenerationResult:
        """Genera una respuesta conversacional completa reutilizando el mismo motor streaming."""
        chunks: list[str] = []
        token_ids: list[int] = []
        final_chunk: StreamChunk | None = None
        for ch in self.stream_chat(
            messages,
            params,
            language=language,
            cancel_event=cancel_event,
            use_prefix_cache=use_prefix_cache,
            assistant_prefix=assistant_prefix,
        ):
            if ch.text_delta:
                chunks.append(ch.text_delta)
            if ch.token_id is not None:
                token_ids.append(ch.token_id)
            if ch.is_final:
                final_chunk = ch

        assert final_chunk is not None and final_chunk.finish_reason is not None
        return GenerationResult(
            reply="".join(chunks).strip(),
            token_ids=token_ids,
            finish_reason=final_chunk.finish_reason,
            prompt_tokens=final_chunk.prompt_tokens,
            generated_tokens=final_chunk.generated_tokens,
            truncated_turns=final_chunk.truncated_turns,
            user_message_truncated=final_chunk.user_message_truncated,
            ttft_ms=final_chunk.ttft_ms,
            elapsed_seconds=final_chunk.elapsed_seconds,
            tokens_per_sec=final_chunk.tokens_per_sec,
        )
