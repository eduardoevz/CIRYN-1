"""Entrenador SFT en FP32 (CPU o una GPU) con máscara `-100`, replay y control anti-olvido."""

from __future__ import annotations

import logging
import math
import shutil
import signal
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import psutil
import torch
from torch import Tensor
from torch.nn import functional as F

from ciryn.config.schema import HardwareConfig, SFTConfig, TrainConfig
from ciryn.data.sft_dataset import IGNORE_INDEX, SFTDataset, collate_sft_batch
from ciryn.model.transformer import CIRYNTransformer
from ciryn.training.checkpoint import (
    TrainingState,
    load_training_checkpoint,
    prune_old_checkpoints,
    save_training_checkpoint,
    verify_checkpoint_integrity,
)
from ciryn.training.dataset import MemmapDataset
from ciryn.training.optim import (
    build_adamw_optimizer,
    collect_unique_trainable_params,
    compute_cosine_warmup_lr,
    set_optimizer_lr,
)
from ciryn.training.release import read_safetensors_header
from ciryn.training.runtime import TrainingRuntime
from ciryn.training.session_control import StopFlagController
from ciryn.training.tracker import ExperimentTracker


def _safe_ppl(loss: float) -> float:
    return math.exp(min(loss, 20.0))


def sft_token_weights(y: Tensor, cfg: SFTConfig) -> Tensor | None:
    """Peso de cada etiqueta de un micro-lote SFT; `None` si todas pesan igual (por defecto)."""
    by_example = cfg.loss_reduction == "example"
    if not by_example and (cfg.decision_tokens == 0 or cfg.decision_token_weight == 1.0):
        return None
    supervised = y != IGNORE_INDEX
    weights = supervised.to(torch.float32)
    if cfg.decision_tokens > 0:
        # Posición (desde 1) dentro de cada respuesta: resta lo contado antes de que empiece
        seen = supervised.cumsum(dim=1)
        position = seen - seen.masked_fill(supervised, 0).cummax(dim=1).values
        weights[supervised & (position <= cfg.decision_tokens)] *= cfg.decision_token_weight
    if by_example:
        totals = weights.sum(dim=1, keepdim=True)
        weights = weights / totals.masked_fill(totals == 0, 1.0)
    return weights


def accumulation_weights(sup_counts: Sequence[float], is_replay: Sequence[bool]) -> list[float]:
    """Peso de cada micro-lote en la pérdida de una ventana de acumulación.

    Cada micro-lote de replay pesa `1/n`. El resto se reparte entre los micro-lotes SFT según
    sus tokens supervisados o la suma de sus pesos (`sft_token_weights`). Es una desviación
    aprobada del objetivo 1 del plan de la Fase 20: ponderar también el replay por tokens le
    daría cerca del 87 % del gradiente.
    """
    n = len(sup_counts)
    sft_total = sum(c for c, replay in zip(sup_counts, is_replay, strict=True) if not replay)
    sft_share = 1.0 - sum(is_replay) / n
    return [
        1.0 / n if replay else (sft_share * count / sft_total if count > 0 else 0.0)
        for count, replay in zip(sup_counts, is_replay, strict=True)
    ]


@torch.no_grad()
def evaluate_sft_split(
    model: CIRYNTransformer,
    dataset: SFTDataset,
    *,
    batch_size: int,
) -> float:
    """Calcula la pérdida cross-entropy media sobre los tokens supervisados (`!= -100`)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_weighted = 0.0
    total_supervised = 0
    try:
        for offset in range(0, len(dataset), batch_size):
            batch = [dataset[i] for i in range(offset, min(offset + batch_size, len(dataset)))]
            x, y = collate_sft_batch(
                batch,
                pad_id=dataset.pad_id,
                max_seq_len=dataset.max_seq_len,
            )
            sup_count = int((y != -100).sum().item())
            if sup_count == 0:
                continue
            out = model(x.to(device), targets=y.to(device), ignore_index=-100)
            assert out.loss is not None
            total_weighted += float(out.loss.item()) * float(sup_count)
            total_supervised += sup_count
    finally:
        if was_training:
            model.train()
    if total_supervised == 0:
        raise RuntimeError("No hay tokens supervisados en el split de evaluación SFT.")
    return total_weighted / float(total_supervised)


class CIRYNSFTTrainer:
    """Entrenador SFT reutilizando los primitivos de optimización y checkpointing de CIRYN-1."""

    def __init__(
        self,
        *,
        model: CIRYNTransformer,
        sft_cfg: SFTConfig,
        hw_cfg: HardwareConfig,
        train_ds: SFTDataset,
        val_sft_es: SFTDataset,
        val_sft_en: SFTDataset,
        val_pretrain_es: MemmapDataset | None,
        val_pretrain_en: MemmapDataset | None,
        pretrain_replay_ds: MemmapDataset | None,
        checkpoint_root: Path,
        tracker: ExperimentTracker,
        config_resolved: dict[str, Any],
        seed: int,
        stop_file: Path | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.runtime = TrainingRuntime.from_config(hw_cfg)
        if self.runtime.use_fp16 or self.runtime.is_distributed:
            raise ValueError("El SFT se entrena en FP32 y en un solo dispositivo (ADR-012).")
        self.model = model.to(self.runtime.device)  # antes de crear el optimizador
        self.sft_cfg = sft_cfg
        self.hw_cfg = hw_cfg
        self.train_ds = train_ds
        self.val_sft_es = val_sft_es
        self.val_sft_en = val_sft_en
        self.val_pretrain_es = val_pretrain_es
        self.val_pretrain_en = val_pretrain_en
        self.pretrain_replay_ds = pretrain_replay_ds
        self.checkpoint_root = checkpoint_root.resolve()
        self.tracker = tracker
        self.config_resolved = config_resolved
        self.seed = seed
        self._stop_controller = StopFlagController(stop_file) if stop_file is not None else None
        self.logger = logger or logging.getLogger("ciryn.sft_trainer")

        # Adaptador ligero a TrainConfig para reutilizar exactamente build_adamw_optimizer (Regla 7)
        opt_bridge = TrainConfig(
            seq_len=sft_cfg.seq_len,
            micro_batch_size=sft_cfg.micro_batch_size,
            grad_accum_steps=sft_cfg.grad_accum_steps,
            max_steps=100,
            warmup_steps=5,
            lr_max=sft_cfg.lr_max,
            lr_min=sft_cfg.lr_min,
            weight_decay=sft_cfg.weight_decay,
            beta1=sft_cfg.beta1,
            beta2=sft_cfg.beta2,
            eps=sft_cfg.eps,
            grad_clip=sft_cfg.grad_clip,
        )
        self.optimizer, self.optim_stats = build_adamw_optimizer(model, opt_bridge)
        self._unique_params = collect_unique_trainable_params(model)
        self.rng = np.random.default_rng(seed)
        if self.runtime.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.runtime.device)

        self.global_step = 0
        self.tokens_seen = 0
        self.supervised_tokens_seen = 0
        self.elapsed_train_seconds = 0.0
        self.best_val_sft_loss = float("inf")
        self.best_step = 0
        self.baseline_pretrain_loss: float | None = None
        self.eval_history: list[dict[str, Any]] = []
        self._total_steps: int | None = None
        # Posición en los datos: permutación de la época en curso y ejemplos ya usados
        self._perm: np.ndarray = np.empty(0, dtype=np.int64)
        self._cursor = 0
        self._epoch_idx = 0
        self._stop_requested = False
        self._stop_reason = "completed"
        self._proc = psutil.Process()
        self.peak_rss_mb = self._current_rss_mb()

    def _current_rss_mb(self) -> float:
        return float(self._proc.memory_info().rss) / (1024.0 * 1024.0)

    def _update_peak_rss(self) -> float:
        rss = self._current_rss_mb()
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        return rss

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        self._stop_requested = True
        self._stop_reason = f"signal_{signum}"
        self.logger.warning("Señal %d recibida en SFT: cerrando limpiamente...", signum)

    def evaluate_all(self) -> dict[str, Any]:
        """Evalúa `val_sft_es`, `val_sft_en` y opcionalmente `val_pretrain_es`/`val_pretrain_en`."""
        t0 = time.perf_counter()
        sft_es = evaluate_sft_split(
            self.model, self.val_sft_es, batch_size=self.sft_cfg.micro_batch_size
        )
        sft_en = evaluate_sft_split(
            self.model, self.val_sft_en, batch_size=self.sft_cfg.micro_batch_size
        )
        sft_mean = 0.5 * (sft_es + sft_en)

        pre_es_loss: float | None = None
        pre_en_loss: float | None = None
        pre_mean_loss: float | None = None
        pre_drift: float | None = None

        if self.val_pretrain_es is not None and self.val_pretrain_en is not None:
            from ciryn.evaluation.perplexity import evaluate_memmap_perplexity

            res_es = evaluate_memmap_perplexity(
                self.model,
                self.val_pretrain_es,
                split_name="val_es.bin",
                language="es",
                batch_size=self.sft_cfg.micro_batch_size,
                max_blocks=self.sft_cfg.pretrain_eval_blocks,
            )
            res_en = evaluate_memmap_perplexity(
                self.model,
                self.val_pretrain_en,
                split_name="val_en.bin",
                language="en",
                batch_size=self.sft_cfg.micro_batch_size,
                max_blocks=self.sft_cfg.pretrain_eval_blocks,
            )
            pre_es_loss = res_es.loss
            pre_en_loss = res_en.loss
            pre_mean_loss = 0.5 * (pre_es_loss + pre_en_loss)
            if self.baseline_pretrain_loss is None:
                self.baseline_pretrain_loss = pre_mean_loss
            pre_drift = pre_mean_loss - self.baseline_pretrain_loss

        dt = time.perf_counter() - t0
        return {
            "val_sft_es_loss": round(sft_es, 6),
            "val_sft_es_ppl": round(_safe_ppl(sft_es), 4),
            "val_sft_en_loss": round(sft_en, 6),
            "val_sft_en_ppl": round(_safe_ppl(sft_en), 4),
            "val_sft_mean_loss": round(sft_mean, 6),
            "val_sft_mean_ppl": round(_safe_ppl(sft_mean), 4),
            "val_pretrain_es_loss": round(pre_es_loss, 6) if pre_es_loss is not None else None,
            "val_pretrain_es_ppl": (
                round(_safe_ppl(pre_es_loss), 4) if pre_es_loss is not None else None
            ),
            "val_pretrain_en_loss": round(pre_en_loss, 6) if pre_en_loss is not None else None,
            "val_pretrain_en_ppl": (
                round(_safe_ppl(pre_en_loss), 4) if pre_en_loss is not None else None
            ),
            "val_pretrain_mean_loss": (
                round(pre_mean_loss, 6) if pre_mean_loss is not None else None
            ),
            "pretrain_loss_drift": round(pre_drift, 6) if pre_drift is not None else None,
            "eval_seconds": round(dt, 3),
        }

    def _save_ckpt(self, *, dirname: str | None = None, update_latest: bool = True) -> Path:
        state = TrainingState(
            global_step=self.global_step,
            tokens_seen=self.tokens_seen,
            best_val_loss=self.best_val_sft_loss,
            experiment_id=self.tracker.experiment_id,
            elapsed_train_seconds=self.elapsed_train_seconds,
            extra_state={
                "permutation": self._perm.tolist(),
                "cursor": self._cursor,
                "epoch_idx": self._epoch_idx,
                "total_steps": self._total_steps,
                "best_step": self.best_step,
                "baseline_pretrain_loss": self.baseline_pretrain_loss,
                "supervised_tokens_seen": self.supervised_tokens_seen,
                "eval_history": self.eval_history,
            },
        )
        info = save_training_checkpoint(
            self.checkpoint_root,
            model=self.model,
            optimizer=self.optimizer,
            sampler_rng=self.rng,
            state=state,
            config_resolved=self.config_resolved,
            dirname=dirname,
            update_latest_pointer=update_latest,
            cuda_rng_states=self.runtime.cuda_rng_states(),
        )
        if dirname is None:
            prune_old_checkpoints(self.checkpoint_root, keep_last_k=self.sft_cfg.keep_last_k)
        return info.path

    def resume_from(self, checkpoint_dir: Path) -> TrainingState:
        """Restaura el estado completo; `checkpoint_dir` puede ser de solo lectura."""
        restored = load_training_checkpoint(
            checkpoint_dir, model=self.model, optimizer=self.optimizer, sampler_rng=self.rng
        )
        extra = restored.extra_state
        if extra is None:
            raise ValueError(f"{checkpoint_dir} no guarda el estado del SFT: no se puede reanudar.")
        if len(extra["permutation"]) != len(self.train_ds):
            raise ValueError(
                f"El checkpoint usó {len(extra['permutation'])} ejemplos y ahora hay "
                f"{len(self.train_ds)}: no se puede reanudar con otros datos."
            )
        self.global_step = restored.global_step
        self.tokens_seen = restored.tokens_seen
        self.best_val_sft_loss = restored.best_val_loss
        self.elapsed_train_seconds = restored.elapsed_train_seconds
        self._perm = np.asarray(extra["permutation"], dtype=np.int64)
        self._cursor = int(extra["cursor"])
        self._epoch_idx = int(extra["epoch_idx"])
        self._total_steps = int(extra["total_steps"])
        self.best_step = int(extra["best_step"])
        self.baseline_pretrain_loss = extra["baseline_pretrain_loss"]
        self.supervised_tokens_seen = int(extra["supervised_tokens_seen"])
        self.eval_history = list(extra["eval_history"])
        if self.best_step > 0:
            self._restore_best(checkpoint_dir.resolve().parent / "best")
        self.logger.info(
            "SFT reanudado desde %s | step=%d | best_step=%d | base_pretrain=%s",
            checkpoint_dir,
            self.global_step,
            self.best_step,
            self.baseline_pretrain_loss,
        )
        return restored

    def _restore_best(self, source: Path) -> None:
        """Trae `best/` de la sesión anterior: si esta no lo mejora, sigue siendo el elegido."""
        target = self.checkpoint_root / "best"
        if not target.is_dir():
            verify_checkpoint_integrity(source)
            shutil.copytree(source, target)
        _, metadata = read_safetensors_header(target / "model.safetensors")
        if metadata.get("global_step") != str(self.best_step):
            raise ValueError(
                f"{target} es del paso {metadata.get('global_step')} y el checkpoint espera el "
                f"{self.best_step}. Reanuda desde 'best' o usa otra carpeta de checkpoints."
            )

    def _next_micro_batch(self) -> tuple[Tensor, Tensor, int, bool]:
        """Devuelve `(x, y, tokens supervisados, es replay)` y avanza la posición en los datos."""
        cfg = self.sft_cfg
        if (
            self.pretrain_replay_ds is not None
            and cfg.pretrain_replay_ratio > 0.0
            and float(self.rng.random()) < cfg.pretrain_replay_ratio
        ):
            x, y = self.pretrain_replay_ds.sample_batch(cfg.micro_batch_size, self.rng)
            return x, y, int(y.numel()), True
        if self._cursor + cfg.micro_batch_size > len(self._perm):
            self._epoch_idx += 1
            self._perm = self.rng.permutation(len(self.train_ds))
            self._cursor = 0
        idxs = self._perm[self._cursor : self._cursor + cfg.micro_batch_size]
        self._cursor += cfg.micro_batch_size
        x, y = collate_sft_batch(
            [self.train_ds[int(i)] for i in idxs],
            pad_id=self.train_ds.pad_id,
            max_seq_len=cfg.seq_len,
        )
        return x, y, int((y != -100).sum().item()), False

    def _micro_batch_loss(self, x: Tensor, y: Tensor, token_weights: Tensor | None) -> Tensor:
        """Pérdida media del micro-lote, ponderada por `token_weights` si los hay."""
        device = self.runtime.device
        if token_weights is None:
            out = self.model(x.to(device), targets=y.to(device), ignore_index=IGNORE_INDEX)
            loss: Tensor | None = out.loss
            assert loss is not None
            return loss
        logits = self.model(x.to(device)).logits
        token_losses = F.cross_entropy(
            logits.flatten(0, 1),
            y.to(device).flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        flat_weights = token_weights.to(device).flatten()
        return (token_losses * flat_weights).sum() / flat_weights.sum()

    def train(
        self,
        *,
        max_steps_override: int | None = None,
        install_signal_handlers: bool = True,
    ) -> dict[str, Any]:
        """Ejecuta el entrenamiento SFT completo por épocas con monitoreo anti-olvido."""
        cfg = self.sft_cfg
        examples_per_opt = cfg.micro_batch_size * cfg.grad_accum_steps
        steps_per_epoch = max(1, len(self.train_ds) // examples_per_opt)
        total_steps = (
            max_steps_override if max_steps_override is not None else steps_per_epoch * cfg.epochs
        )
        warmup_steps = int(round(total_steps * cfg.warmup_ratio))
        eval_interval = cfg.eval_interval or max(1, steps_per_epoch // cfg.evals_per_epoch)
        max_ram_mb = self.hw_cfg.max_ram_gb * 1024.0
        device = self.runtime.device
        if self._total_steps is not None and self._total_steps != total_steps:
            raise ValueError(
                f"El checkpoint planificó {self._total_steps} pasos y ahora son {total_steps}: "
                "cambiaría el learning rate."
            )
        self._total_steps = total_steps

        meta = self.tracker.record_metadata(self.config_resolved)
        if self._stop_controller is not None:
            self._stop_controller.clear()

        prev_sigint = None
        prev_sigterm = None
        if install_signal_handlers:
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_signal)
            if hasattr(signal, "SIGTERM"):
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, self._handle_signal)

        wall_start = time.perf_counter()
        last_train_loss: float | None = None
        first_train_loss: float | None = None
        last_ckpt_step: int | None = None

        try:
            # Evaluación base en paso 0; al reanudar se conserva la restaurada
            if self.global_step == 0:
                ev0 = self.evaluate_all()
                ev0_rec = {"event": "sft_eval", "step": 0, "epoch": 0.0, **ev0}
                self.eval_history.append(ev0_rec)
                self.tracker.log_metric(ev0_rec)
                self.logger.info(
                    "SFT EVAL step=0 | sft_es=%.4f sft_en=%.4f (mean=%.4f) | "
                    "pretrain_mean=%s (drift=%s)",
                    ev0["val_sft_es_loss"],
                    ev0["val_sft_en_loss"],
                    ev0["val_sft_mean_loss"],
                    ev0["val_pretrain_mean_loss"],
                    ev0["pretrain_loss_drift"],
                )
                self._perm = self.rng.permutation(len(self.train_ds))

            while self.global_step < total_steps:
                if self._stop_requested:
                    break
                if self._stop_controller is not None and self._stop_controller.is_stop_requested():
                    self._stop_reason = "stop_file_requested"
                    break
                if cfg.max_session_minutes is not None:
                    if (time.perf_counter() - wall_start) / 60.0 >= cfg.max_session_minutes:
                        self._stop_reason = "max_session_minutes"
                        break

                lr = compute_cosine_warmup_lr(
                    self.global_step,
                    max_steps=total_steps,
                    warmup_steps=warmup_steps,
                    lr_max=cfg.lr_max,
                    lr_min=cfg.lr_min,
                )
                set_optimizer_lr(self.optimizer, lr)

                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                t_step = time.perf_counter()
                step_loss = 0.0
                step_tokens = 0
                step_sup_tokens = 0

                micro_batches = [self._next_micro_batch() for _ in range(cfg.grad_accum_steps)]
                token_weights = [
                    None if is_replay else sft_token_weights(y, cfg)
                    for _, y, _, is_replay in micro_batches
                ]
                weights = accumulation_weights(
                    [
                        sup_n if tw is None else float(tw.sum().item())
                        for (_, _, sup_n, _), tw in zip(micro_batches, token_weights, strict=True)
                    ],
                    [is_replay for _, _, _, is_replay in micro_batches],
                )
                for (x, y, sup_n, _), tw, weight in zip(
                    micro_batches, token_weights, weights, strict=True
                ):
                    if sup_n == 0:
                        continue  # sin tokens supervisados, cross_entropy daría NaN
                    loss = self._micro_batch_loss(x, y, tw)
                    micro_loss = float(loss.item())
                    if not math.isfinite(micro_loss):
                        raise RuntimeError(
                            f"Pérdida SFT no finita en paso {self.global_step + 1}: {micro_loss}"
                        )
                    (loss * weight).backward()
                    step_loss += micro_loss * weight
                    step_tokens += int(x.numel())
                    step_sup_tokens += sup_n

                grad_norm = (
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            self._unique_params, cfg.grad_clip
                        ).item()
                    )
                    if cfg.grad_clip > 0.0
                    else 0.0
                )
                if not math.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Norma de gradiente no finita en SFT paso {self.global_step + 1}"
                    )

                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                dt = time.perf_counter() - t_step
                self.global_step += 1
                self.tokens_seen += step_tokens
                self.supervised_tokens_seen += step_sup_tokens
                self.elapsed_train_seconds += dt
                if first_train_loss is None:
                    first_train_loss = step_loss
                last_train_loss = step_loss
                rss_mb = self._update_peak_rss()
                epoch_frac = float(self.global_step) / float(steps_per_epoch)

                if (
                    self.global_step == 1
                    or self.global_step % cfg.log_interval == 0
                    or self.global_step == total_steps
                ):
                    tok_s = float(step_tokens) / max(dt, 1e-9)
                    self.tracker.log_metric(
                        {
                            "event": "sft_step",
                            "step": self.global_step,
                            "epoch": round(epoch_frac, 3),
                            "tokens_seen": self.tokens_seen,
                            "supervised_tokens_seen": self.supervised_tokens_seen,
                            "train_loss": round(step_loss, 6),
                            "lr": lr,
                            "grad_norm": round(grad_norm, 6),
                            "tokens_per_sec": round(tok_s, 2),
                            "rss_mb": round(rss_mb, 2),
                            **self.runtime.vram_mb(),
                        }
                    )
                    self.logger.info(
                        "SFT step=%d/%d (ep=%.2f) | loss=%.4f | lr=%.2e | gnorm=%.3f | "
                        "%.1f tok/s | RSS=%.1f MB",
                        self.global_step,
                        total_steps,
                        epoch_frac,
                        step_loss,
                        lr,
                        grad_norm,
                        tok_s,
                        rss_mb,
                    )

                is_eval_step = (
                    self.global_step % eval_interval == 0 or self.global_step == total_steps
                )
                if is_eval_step:
                    ev = self.evaluate_all()
                    drift = ev["pretrain_loss_drift"]
                    drift_ok = drift is None or float(drift) <= cfg.max_pretrain_loss_drift
                    sft_mean = float(ev["val_sft_mean_loss"])
                    is_best = sft_mean < self.best_val_sft_loss and drift_ok
                    if is_best:
                        self.best_val_sft_loss = sft_mean
                        self.best_step = self.global_step

                    ev_rec = {
                        "event": "sft_eval",
                        "step": self.global_step,
                        "epoch": round(epoch_frac, 3),
                        "is_best": is_best,
                        "drift_within_limit": drift_ok,
                        **ev,
                    }
                    self.eval_history.append(ev_rec)
                    self.tracker.log_metric(ev_rec)
                    if is_best:
                        self._save_ckpt(dirname="best", update_latest=False)
                    self._save_ckpt(dirname=None, update_latest=True)
                    last_ckpt_step = self.global_step
                    self.logger.info(
                        "SFT EVAL step=%d (ep=%.2f) | sft_es=%.4f sft_en=%.4f (mean=%.4f) | "
                        "pre_drift=%s | best=%s",
                        self.global_step,
                        epoch_frac,
                        ev["val_sft_es_loss"],
                        ev["val_sft_en_loss"],
                        sft_mean,
                        drift,
                        is_best,
                    )

                if rss_mb > max_ram_mb:
                    self._stop_reason = "max_ram_exceeded"
                    self._stop_requested = True
                    break

            # También al parar por límite de sesión, señal o archivo de parada
            if self.global_step > 0 and last_ckpt_step != self.global_step:
                self._save_ckpt(dirname=None, update_latest=True)

            if self.global_step >= total_steps and self.best_step == 0:
                self._stop_reason = "no_valid_checkpoint"
                self.logger.error("Ningún checkpoint cumple max_pretrain_loss_drift: sin best/.")

        finally:
            if self._stop_controller is not None:
                self._stop_controller.clear()
            if install_signal_handlers:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        wall_seconds = time.perf_counter() - wall_start
        best_eval_row = next(
            (r for r in self.eval_history if self.best_step > 0 and r["step"] == self.best_step),
            None,
        )
        summary: dict[str, Any] = {
            "experiment_id": self.tracker.experiment_id,
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": meta["git_commit"],
            "model_name": self.model.config.name,
            "parameters": self.model.count_parameters(),
            "optimizer_stats": self.optim_stats,
            "seed": self.seed,
            "stop_reason": self._stop_reason,
            "global_step": self.global_step,
            "total_planned_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "epochs_completed": round(float(self.global_step) / float(steps_per_epoch), 3),
            "train_examples": len(self.train_ds),
            "tokens_seen": self.tokens_seen,
            "supervised_tokens_seen": self.supervised_tokens_seen,
            "wall_seconds": round(wall_seconds, 2),
            "train_seconds": round(self.elapsed_train_seconds, 2),
            "avg_tokens_per_sec": round(
                float(self.tokens_seen) / max(self.elapsed_train_seconds, 1e-9), 2
            ),
            "first_train_loss": (
                round(first_train_loss, 6) if first_train_loss is not None else None
            ),
            "last_train_loss": (
                round(last_train_loss, 6) if last_train_loss is not None else None
            ),
            "initial_eval": self.eval_history[0],
            "best_step": self.best_step,
            "best_eval": best_eval_row,
            "last_eval": self.eval_history[-1],
            "eval_history": self.eval_history,
            "device": device.type,
            "dtype": "float32",
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            **self.runtime.vram_mb(),
            "hardware_snapshot": meta["hardware_snapshot"],
        }
        self.tracker.write_summary(summary)
        return summary
