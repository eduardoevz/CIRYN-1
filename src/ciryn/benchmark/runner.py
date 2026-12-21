"""Conector con el modelo y ejecución de los casos.

`ModelAdapter` es lo único que el benchmark sabe del modelo. Para evaluar uno que no sea CIRYN
basta con escribir otra clase con los mismos métodos.
"""

from __future__ import annotations

import math
import time
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from ciryn.benchmark.cases import BenchCase, BenchmarkConfig, DecodingSpec
from ciryn.benchmark.scoring import language_matches, score_reply, text_metrics
from ciryn.inference import (
    ChatTurn,
    CIRYNGenerator,
    GenerationParams,
    GenerationResult,
    load_inference_bundle,
)
from ciryn.training.dataset import MemmapDataset

# `base`: solo preentrenado, no sabe conversar. `chat`: con ajuste conversacional.
ModelKind = Literal["base", "chat"]


@dataclass(frozen=True)
class Reply:
    """Respuesta de un modelo a un caso."""

    text: str
    finished: bool
    generated_tokens: int
    ttft_ms: float
    tokens_per_sec: float
    truncated: bool = False


class ModelAdapter(Protocol):
    """Lo que el benchmark necesita de un modelo."""

    @property
    def max_context(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    def describe(self) -> dict[str, Any]: ...

    def reply(self, case: BenchCase, decoding: DecodingSpec, seed: int) -> Reply: ...

    def option_scores(
        self, case: BenchCase, options: Sequence[str], *, chat: bool
    ) -> list[float] | None: ...

    def text_nats(self, text: str) -> tuple[float, int]: ...

    def step_times(self, prompt_tokens: int, new_tokens: int) -> list[float]: ...


class CirynAdapter:
    """Conector para cualquier checkpoint CIRYN: lee la arquitectura de su carpeta."""

    def __init__(
        self,
        checkpoint_dir: Path,
        tokenizer_dir: Path,
        config: BenchmarkConfig,
        *,
        device: str = "cpu",
        threads: int = 4,
    ) -> None:
        self.model, self.tokenizer, self.info = load_inference_bundle(
            checkpoint_dir, tokenizer_dir, num_threads=threads, device=device
        )
        self._device = next(self.model.parameters()).device
        self._system = {"es": config.system_prompt_es, "en": config.system_prompt_en}
        self.generator = CIRYNGenerator(
            self.model,
            self.tokenizer,
            self.info,
            system_prompt_es=config.system_prompt_es,
            system_prompt_en=config.system_prompt_en,
        )

    @property
    def max_context(self) -> int:
        return self.info.max_seq_len

    @property
    def device(self) -> torch.device:
        return self._device

    def describe(self) -> dict[str, Any]:
        """Datos del modelo, sin rutas del equipo."""
        return {
            "release": self.info.release_version,
            "stage": self.info.stage,
            "architecture": self.info.model_name,
            "parameters": self.info.parameters,
            "max_context": self.info.max_seq_len,
            "model_sha256": self.info.model_sha256,
            "tokenizer_sha256": self.info.tokenizer_sha256,
            "size_mb": round(self.info.model_size_bytes / 1024**2, 1),
            "dtype": self.info.dtype,
        }

    def _turns(self, case: BenchCase) -> list[ChatTurn]:
        turns = [ChatTurn(role="system", content=self._system[case.input_language])]
        for role, content in case.messages:
            turns.append(ChatTurn(role=role, content=content))  # type: ignore[arg-type]
        return turns

    def reply(self, case: BenchCase, decoding: DecodingSpec, seed: int) -> Reply:
        params = GenerationParams(**decoding.model_dump(), seed=seed)
        if case.kind == "completion":
            return self._complete(case.last_user_message, params)
        out: GenerationResult = self.generator.generate_chat(
            self._turns(case), params, language=case.input_language
        )
        return Reply(
            text=out.reply,
            finished=out.finish_reason in ("im_end", "eos"),
            generated_tokens=out.generated_tokens,
            ttft_ms=out.ttft_ms,
            tokens_per_sec=out.tokens_per_sec,
            truncated=out.truncated_turns > 0 or out.user_message_truncated,
        )

    def _complete(self, prompt: str, params: GenerationParams) -> Reply:
        chunks = list(self.generator.stream_tokens(self.tokenizer.encode(prompt), params))
        last = chunks[-1]
        return Reply(
            text="".join(c.text_delta for c in chunks).strip(),
            finished=last.finish_reason in ("im_end", "eos"),
            generated_tokens=last.generated_tokens,
            ttft_ms=last.ttft_ms,
            tokens_per_sec=last.tokens_per_sec,
        )

    @torch.inference_mode()
    def option_scores(
        self, case: BenchCase, options: Sequence[str], *, chat: bool
    ) -> list[float] | None:
        """Log-probabilidad por byte de cada opción, o `None` si el caso no entra."""
        if chat:
            turns = [{"role": t.role, "content": t.content} for t in self._turns(case)]
            prompt = self.tokenizer.format_chat(turns, add_generation_prompt=True)
            prefix = ""
        else:
            prompt = "\n".join(content for _, content in case.messages)
            prefix = " "
        prompt_ids = self.tokenizer.encode(prompt)
        scores: list[float] = []
        for option in options:
            option_ids = self.tokenizer.encode(prefix + option)
            ids = prompt_ids + option_ids
            if len(ids) > self.max_context:
                return None
            inputs = torch.tensor([ids[:-1]], dtype=torch.long, device=self._device)
            logits = self.model(inputs).logits[0, -len(option_ids) :].float()
            targets = torch.tensor(option_ids, dtype=torch.long, device=self._device)
            nats = float(F.cross_entropy(logits, targets, reduction="sum"))
            scores.append(-nats / len((prefix + option).encode("utf-8")))
        return scores

    @torch.inference_mode()
    def text_nats(self, text: str) -> tuple[float, int]:
        """Nats de un documento completo, con ventana deslizante si no entra en el contexto.

        Cada token se puntúa una sola vez y con al menos medio contexto detrás, salvo al
        principio del documento. Empieza después de `eos`, como en el entrenamiento.
        """
        ids = [self.tokenizer.eos_id, *self.tokenizer.encode(text)]
        nats, scored, begin = 0.0, 1, 0
        while scored < len(ids):
            end = min(begin + self.max_context, len(ids))
            window = torch.tensor([ids[begin:end]], dtype=torch.long, device=self.device)
            fresh = end - scored
            logits = self.model(window[:, :-1]).logits[0, -fresh:].float()
            nats += float(F.cross_entropy(logits, window[0, -fresh:], reduction="sum"))
            scored = end
            begin += self.max_context // 2
        return nats, len(ids) - 1

    @torch.inference_mode()
    def block_perplexity(
        self, split_path: Path, *, seq_len: int = 512, max_blocks: int = 512, batch_size: int = 2
    ) -> float:
        """Perplejidad sobre bloques sin solapar de un `test_*.bin`.

        Es el método de los valores publicados de CIRYN-1 (`evaluate_memmap_perplexity`), que
        solo sirve para modelos con el mismo tokenizador.
        """
        nats, tokens = 0.0, 0
        with MemmapDataset(split_path, seq_len=seq_len) as dataset:
            total = (dataset.num_tokens - 1) // seq_len
            if total < 1:
                raise ValueError(f"{split_path.name} no llega a un bloque de {seq_len} tokens")
            blocks = np.linspace(0, total - 1, num=min(total, max_blocks), dtype=np.int64)
            for offset in range(0, len(blocks), batch_size):
                x, y = dataset.get_batch_at_starts(blocks[offset : offset + batch_size] * seq_len)
                logits = self.model(x.to(self.device)).logits.float()
                targets = y.to(self.device).reshape(-1)
                nats += float(
                    F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets, reduction="sum")
                )
                tokens += int(y.numel())
        return round(math.exp(min(nats / tokens, 20.0)), 4)

    def _clock(self) -> float:
        # Las operaciones en GPU son asíncronas: sin esperar, se mediría solo el envío.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.inference_mode()
    def step_times(self, prompt_tokens: int, new_tokens: int) -> list[float]:
        """Milisegundos de cada paso con caché KV: el primero es el tiempo al primer token."""
        fixed = torch.Generator().manual_seed(0)
        ids = torch.randint(16, 500, (1, prompt_tokens), generator=fixed).to(self.device)
        times: list[float] = []
        cache = None
        for _ in range(new_tokens):
            start = self._clock()
            out = self.model(ids, past_key_values=cache, use_cache=True)
            ids = out.logits[:, -1:].argmax(dim=-1)
            cache = out.past_key_values
            times.append((self._clock() - start) * 1000.0)
        return times


def case_seed(seed: int, case_id: str) -> int:
    """Semilla propia de cada caso: agregar casos no cambia las respuestas de los demás."""
    return zlib.crc32(f"{seed}:{case_id}".encode())


def run_cases(
    adapter: ModelAdapter,
    config: BenchmarkConfig,
    cases: Sequence[BenchCase],
    *,
    model_kind: ModelKind,
) -> Iterator[dict[str, Any]]:
    """Ejecuta los casos y devuelve una fila por respuesta, elección u omisión.

    Un modelo `base` no recibe preguntas de conversación: solo continúa frases y elige entre
    las opciones de los casos que tienen respuestas correctas e incorrectas.
    """
    for case in cases:
        head = {
            "case_id": case.case_id,
            "suite": case.suite,
            "kind": case.kind,
            "category": case.category,
            "language": case.language,
            "difficulty": case.difficulty,
        }
        if case.min_context > adapter.max_context:
            yield {**head, "type": "skipped", "reason": "min_context"}
            continue

        if case.expected and case.forbidden:
            options = [*case.expected, *case.forbidden]
            scores = adapter.option_scores(case, options, chat=model_kind == "chat")
            if scores is None:
                yield {**head, "type": "skipped", "reason": "choice_too_long"}
            else:
                best_right = max(scores[: len(case.expected)])
                yield {
                    **head,
                    "type": "choice",
                    "correct": best_right > max(scores[len(case.expected) :]),
                    "chance": len(case.expected) / len(options),
                }

        if case.kind == "chat" and model_kind == "base":
            continue
        for seed in config.seeds:
            reply = adapter.reply(case, config.decoding[case.kind], case_seed(seed, case.case_id))
            yield {
                **head,
                "type": "reply",
                "seed": seed,
                "reply": reply.text,
                "correct": score_reply(case, reply.text),
                "language_ok": language_matches(reply.text, case.language),
                "finished": reply.finished,
                "truncated": reply.truncated,
                "generated_tokens": reply.generated_tokens,
                "ttft_ms": reply.ttft_ms,
                "tokens_per_sec": reply.tokens_per_sec,
                **text_metrics(reply.text),
            }
