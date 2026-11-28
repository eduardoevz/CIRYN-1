"""Motor de entrenamiento autoregresivo FP32 en CPU para CIRYN-1 (Fase 05/06)."""

from __future__ import annotations

import logging
import math
import signal
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import psutil
import torch

from ciryn.config.schema import HardwareConfig, TrainConfig
from ciryn.model.transformer import CIRYNTransformer
from ciryn.tokenizer.wrapper import CIRYNTokenizer
from ciryn.training.checkpoint import (
    TrainingState,
    load_training_checkpoint,
    prune_old_checkpoints,
    save_training_checkpoint,
)
from ciryn.training.dataset import MemmapDataset
from ciryn.training.optim import (
    build_adamw_optimizer,
    collect_unique_trainable_params,
    compute_cosine_warmup_lr,
    set_optimizer_lr,
)
from ciryn.training.session_control import StopFlagController
from ciryn.training.tracker import ExperimentTracker


@dataclass(frozen=True)
class EvalResult:
    """Métricas deterministas de validación sobre `val_es` y `val_en`."""

    val_es_loss: float
    val_es_ppl: float
    val_en_loss: float
    val_en_ppl: float
    val_mean_loss: float
    val_mean_ppl: float
    eval_seconds: float

    def to_dict(self) -> dict[str, float]:
        return {
            "val_es_loss": round(self.val_es_loss, 6),
            "val_es_ppl": round(self.val_es_ppl, 4),
            "val_en_loss": round(self.val_en_loss, 6),
            "val_en_ppl": round(self.val_en_ppl, 4),
            "val_mean_loss": round(self.val_mean_loss, 6),
            "val_mean_ppl": round(self.val_mean_ppl, 4),
            "eval_seconds": round(self.eval_seconds, 3),
        }


def _safe_ppl(loss: float) -> float:
    return math.exp(min(loss, 20.0))


@torch.no_grad()
def evaluate_split(
    model: CIRYNTransformer,
    dataset: MemmapDataset,
    *,
    batch_size: int,
    max_batches: int,
) -> float:
    """Calcula la pérdida cross-entropy media determinista en un split de validación."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0
    try:
        for x, y in dataset.iter_eval_batches(batch_size=batch_size, max_batches=max_batches):
            out = model(x, targets=y)
            assert out.loss is not None
            total_loss += float(out.loss.item())
            n_batches += 1
    finally:
        if was_training:
            model.train()
    if n_batches == 0:
        raise RuntimeError(f"No se generaron lotes de evaluación para {dataset.bin_path}")
    return total_loss / float(n_batches)


@torch.no_grad()
def generate_greedy_sample(
    model: CIRYNTransformer,
    tokenizer: CIRYNTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Genera una muestra diagnóstica determinista (greedy + KV-cache) sin alterar RNG."""
    was_training = model.training
    model.eval()
    try:
        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [tokenizer.bos_id]

        max_ctx = model.config.max_seq_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]
        steps = min(max_new_tokens, max(0, max_ctx - len(prompt_ids)))

        generated: list[int] = []
        if steps > 0:
            inp = torch.tensor([prompt_ids], dtype=torch.long)
            out = model(inp, use_cache=True)
            past_kv = out.past_key_values
            next_id = int(torch.argmax(out.logits[0, -1]).item())
            generated.append(next_id)

            for _ in range(steps - 1):
                if next_id == tokenizer.eos_id:
                    break
                step_inp = torch.tensor([[next_id]], dtype=torch.long)
                out = model(step_inp, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_id = int(torch.argmax(out.logits[0, -1]).item())
                generated.append(next_id)

        continuation = tokenizer.decode(generated, skip_special_tokens=False)
        return {
            "prompt": prompt,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated),
            "continuation": continuation,
        }
    finally:
        if was_training:
            model.train()


class CIRYNTrainer:
    """Entrenador autoregresivo reproducible con checkpointing atómico y control térmico."""

    def __init__(
        self,
        *,
        model: CIRYNTransformer,
        train_cfg: TrainConfig,
        hw_cfg: HardwareConfig,
        train_ds: MemmapDataset,
        val_es_ds: MemmapDataset | None,
        val_en_ds: MemmapDataset | None,
        checkpoint_root: Path,
        tracker: ExperimentTracker,
        config_resolved: dict[str, Any],
        seed: int,
        tokenizer: CIRYNTokenizer | None = None,
        stop_file: Path | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model = model
        self.train_cfg = train_cfg
        self.hw_cfg = hw_cfg
        self.train_ds = train_ds
        self.val_es_ds = val_es_ds
        self.val_en_ds = val_en_ds
        self.checkpoint_root = checkpoint_root.resolve()
        self.tracker = tracker
        self.config_resolved = config_resolved
        self.seed = seed
        self.tokenizer = tokenizer
        self._stop_controller = StopFlagController(stop_file) if stop_file is not None else None
        self.logger = logger or logging.getLogger("ciryn.trainer")

        self.optimizer, self.optim_stats = build_adamw_optimizer(model, train_cfg)
        self._unique_params = collect_unique_trainable_params(model)
        self.sampler_rng = np.random.default_rng(seed)

        self.global_step: int = 0
        self.tokens_seen: int = 0
        self.best_val_loss: float = float("inf")
        self.elapsed_train_seconds: float = 0.0
        self.last_train_loss: float | None = None
        self.last_eval: EvalResult | None = None
        self.initial_eval: EvalResult | None = None

        self._stop_requested: bool = False
        self._stop_reason: str = "completed"
        self._proc = psutil.Process()
        self.peak_rss_mb: float = self._current_rss_mb()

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
        self.logger.warning(
            "Señal %d recibida: finalizando paso en curso y guardando checkpoint limpio...",
            signum,
        )

    def resume_from(self, checkpoint_dir: Path, *, verify_checksums: bool = True) -> TrainingState:
        """Restaura estado completo (pesos, AdamW y todos los RNGs) desde un checkpoint."""
        restored = load_training_checkpoint(
            checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            sampler_rng=self.sampler_rng,
            verify_checksums=verify_checksums,
        )
        self.global_step = restored.global_step
        self.tokens_seen = restored.tokens_seen
        self.best_val_loss = restored.best_val_loss
        self.elapsed_train_seconds = restored.elapsed_train_seconds
        self.logger.info(
            "Reanudado desde %s | step=%d | tokens=%d | best_val=%.4f",
            checkpoint_dir.name,
            self.global_step,
            self.tokens_seen,
            self.best_val_loss,
        )
        return restored

    def evaluate(self) -> EvalResult | None:
        """Ejecuta evaluación determinista en `val_es` y `val_en` si están configurados."""
        if self.val_es_ds is None or self.val_en_ds is None:
            return None
        t0 = time.perf_counter()
        es_loss = evaluate_split(
            self.model,
            self.val_es_ds,
            batch_size=self.train_cfg.micro_batch_size,
            max_batches=self.train_cfg.eval_batches,
        )
        en_loss = evaluate_split(
            self.model,
            self.val_en_ds,
            batch_size=self.train_cfg.micro_batch_size,
            max_batches=self.train_cfg.eval_batches,
        )
        mean_loss = 0.5 * (es_loss + en_loss)
        dt = time.perf_counter() - t0
        return EvalResult(
            val_es_loss=es_loss,
            val_es_ppl=_safe_ppl(es_loss),
            val_en_loss=en_loss,
            val_en_ppl=_safe_ppl(en_loss),
            val_mean_loss=mean_loss,
            val_mean_ppl=_safe_ppl(mean_loss),
            eval_seconds=dt,
        )

    def _current_state(self) -> TrainingState:
        return TrainingState(
            global_step=self.global_step,
            tokens_seen=self.tokens_seen,
            best_val_loss=self.best_val_loss,
            experiment_id=self.tracker.experiment_id,
            elapsed_train_seconds=self.elapsed_train_seconds,
        )

    def _save_step_checkpoint(self, milestone_steps: set[int]) -> Path:
        info = save_training_checkpoint(
            self.checkpoint_root,
            model=self.model,
            optimizer=self.optimizer,
            sampler_rng=self.sampler_rng,
            state=self._current_state(),
            config_resolved=self.config_resolved,
            update_latest_pointer=True,
        )
        pruned = prune_old_checkpoints(
            self.checkpoint_root,
            keep_last_k=self.train_cfg.keep_last_k,
            protected_steps=milestone_steps,
        )
        self.tracker.log_metric(
            {
                "event": "checkpoint",
                "step": self.global_step,
                "tokens_seen": self.tokens_seen,
                "path": info.path.name,
                "size_mb": round(info.total_bytes / (1024.0 * 1024.0), 2),
                "save_seconds": round(info.save_seconds, 3),
                "pruned_count": len(pruned),
            }
        )
        self.logger.info(
            "Checkpoint %s guardado (%.2f MB en %.2f s; rotados=%d)",
            info.path.name,
            info.total_bytes / (1024.0 * 1024.0),
            info.save_seconds,
            len(pruned),
        )
        return info.path

    def _save_best_checkpoint(self) -> Path:
        info = save_training_checkpoint(
            self.checkpoint_root,
            model=self.model,
            optimizer=self.optimizer,
            sampler_rng=self.sampler_rng,
            state=self._current_state(),
            config_resolved=self.config_resolved,
            dirname="best",
            update_latest_pointer=False,
        )
        self.logger.info(
            "Nuevo mejor modelo guardado en best/ | step=%d | val_mean=%.4f",
            self.global_step,
            self.best_val_loss,
        )
        return info.path

    def _run_eval_and_track(self) -> EvalResult | None:
        ev = self.evaluate()
        if ev is None:
            return None
        self.last_eval = ev
        if self.global_step == 0 and self.initial_eval is None:
            self.initial_eval = ev

        is_best = ev.val_mean_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = ev.val_mean_loss
            if self.global_step > 0:
                self._save_best_checkpoint()

        rss = self._update_peak_rss()
        self.tracker.log_metric(
            {
                "event": "eval",
                "step": self.global_step,
                "tokens_seen": self.tokens_seen,
                **ev.to_dict(),
                "is_best": is_best,
                "rss_mb": round(rss, 2),
            }
        )
        self.logger.info(
            "EVAL step=%d | tokens=%d | val_es=%.4f (ppl %.1f) | "
            "val_en=%.4f (ppl %.1f) | mean=%.4f | %.2f s",
            self.global_step,
            self.tokens_seen,
            ev.val_es_loss,
            ev.val_es_ppl,
            ev.val_en_loss,
            ev.val_en_ppl,
            ev.val_mean_loss,
            ev.eval_seconds,
        )
        return ev

    def _compute_grad_norm(self) -> float:
        if self.train_cfg.grad_clip > 0.0:
            return float(
                torch.nn.utils.clip_grad_norm_(
                    self._unique_params,
                    self.train_cfg.grad_clip,
                ).item()
            )
        sq_sum = 0.0
        for p in self._unique_params:
            if p.grad is not None:
                norm_val = float(p.grad.detach().norm(2).item())
                sq_sum += norm_val * norm_val
        return math.sqrt(sq_sum)

    def train(
        self,
        *,
        max_session_steps: int | None = None,
        max_session_minutes: float | None = None,
        install_signal_handlers: bool = True,
    ) -> dict[str, Any]:
        """Ejecuta el bucle principal de entrenamiento con parada limpia y resumen final."""
        cfg = self.train_cfg
        eff_max_session_steps = (
            max_session_steps if max_session_steps is not None else cfg.max_session_steps
        )
        eff_max_session_minutes = (
            max_session_minutes if max_session_minutes is not None else cfg.max_session_minutes
        )
        milestone_set = set(cfg.milestone_steps)
        max_ram_mb = self.hw_cfg.max_ram_gb * 1024.0

        meta = self.tracker.record_metadata(self.config_resolved)

        prev_sigint = None
        prev_sigterm = None
        if install_signal_handlers:
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_signal)
            if hasattr(signal, "SIGTERM"):
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, self._handle_signal)

        session_wall_start = time.perf_counter()
        session_steps = 0
        session_tokens = 0
        session_train_seconds = 0.0
        last_checkpoint_step: int | None = None
        step_losses: list[float] = []
        self._stop_requested = False
        self._stop_reason = "completed"
        if self._stop_controller is not None:
            self._stop_controller.clear()

        try:
            # Evaluación inicial en paso 0 (solo en corridas nuevas)
            if self.global_step == 0:
                self._run_eval_and_track()

            while self.global_step < cfg.max_steps:
                if self._stop_requested:
                    break
                if self._stop_controller is not None and self._stop_controller.is_stop_requested():
                    self._stop_reason = "stop_file_requested"
                    self.logger.warning(
                        "Bandera de parada detectada (%s): guardando checkpoint y saliendo...",
                        self._stop_controller.flag_path.name,
                    )
                    break
                if eff_max_session_steps is not None and session_steps >= eff_max_session_steps:
                    self._stop_reason = "max_session_steps"
                    break
                if eff_max_session_minutes is not None:
                    elapsed_min = (time.perf_counter() - session_wall_start) / 60.0
                    if elapsed_min >= eff_max_session_minutes:
                        self._stop_reason = "max_session_minutes"
                        break

                lr = compute_cosine_warmup_lr(
                    self.global_step,
                    max_steps=cfg.max_steps,
                    warmup_steps=cfg.warmup_steps,
                    lr_max=cfg.lr_max,
                    lr_min=cfg.lr_min,
                )
                set_optimizer_lr(self.optimizer, lr)

                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                t_step = time.perf_counter()
                step_loss = 0.0

                for _ in range(cfg.grad_accum_steps):
                    x, y = self.train_ds.sample_batch(cfg.micro_batch_size, self.sampler_rng)
                    out = self.model(x, targets=y)
                    assert out.loss is not None
                    micro_loss = float(out.loss.item())
                    if not math.isfinite(micro_loss):
                        raise RuntimeError(
                            f"Pérdida no finita detectada en paso {self.global_step + 1}: "
                            f"{micro_loss}"
                        )
                    scaled = out.loss / float(cfg.grad_accum_steps)
                    scaled.backward()
                    step_loss += micro_loss / float(cfg.grad_accum_steps)

                grad_norm = self._compute_grad_norm()
                if not math.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Norma de gradiente no finita en paso {self.global_step + 1}: "
                        f"{grad_norm}"
                    )

                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                step_dt = time.perf_counter() - t_step
                self.global_step += 1
                self.tokens_seen += cfg.tokens_per_step
                self.elapsed_train_seconds += step_dt
                session_steps += 1
                session_tokens += cfg.tokens_per_step
                session_train_seconds += step_dt
                self.last_train_loss = step_loss
                step_losses.append(step_loss)

                rss_mb = self._update_peak_rss()
                tok_per_sec = float(cfg.tokens_per_step) / max(step_dt, 1e-9)

                should_log = (
                    self.global_step == 1
                    or self.global_step % cfg.log_interval == 0
                    or self.global_step == cfg.max_steps
                )
                if should_log:
                    self.tracker.log_metric(
                        {
                            "event": "train_step",
                            "step": self.global_step,
                            "tokens_seen": self.tokens_seen,
                            "train_loss": round(step_loss, 6),
                            "lr": lr,
                            "grad_norm": round(grad_norm, 6),
                            "step_ms": round(step_dt * 1000.0, 2),
                            "tokens_per_sec": round(tok_per_sec, 2),
                            "rss_mb": round(rss_mb, 2),
                            "elapsed_train_seconds": round(self.elapsed_train_seconds, 2),
                        }
                    )
                    self.logger.info(
                        "step=%d/%d | tokens=%d | loss=%.4f | lr=%.2e | "
                        "gnorm=%.3f | %.1f tok/s | RSS=%.1f MB",
                        self.global_step,
                        cfg.max_steps,
                        self.tokens_seen,
                        step_loss,
                        lr,
                        grad_norm,
                        tok_per_sec,
                        rss_mb,
                    )

                if self.global_step % cfg.eval_interval == 0 or self.global_step == cfg.max_steps:
                    self._run_eval_and_track()

                should_ckpt = (
                    self.global_step % cfg.checkpoint_interval == 0
                    or self.global_step in milestone_set
                    or self.global_step == cfg.max_steps
                )
                if should_ckpt:
                    self._save_step_checkpoint(milestone_set)
                    last_checkpoint_step = self.global_step

                if rss_mb > max_ram_mb:
                    self.logger.warning(
                        "Límite RAM excedido (%.1f MB > %.1f MB): activando parada segura.",
                        rss_mb,
                        max_ram_mb,
                    )
                    self._stop_requested = True
                    self._stop_reason = "max_ram_exceeded"
                    break

            # Si se detuvo antes de completar max_steps, asegurar guardado sin pérdida
            if session_steps > 0 and last_checkpoint_step != self.global_step:
                self._save_step_checkpoint(milestone_set)
                last_checkpoint_step = self.global_step

        finally:
            if self._stop_controller is not None:
                self._stop_controller.clear()
            if install_signal_handlers:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        diagnostic_samples: list[dict[str, Any]] = []
        if (
            self.tokenizer is not None
            and cfg.diagnostic_max_new_tokens > 0
            and cfg.diagnostic_prompts
        ):
            for prompt in cfg.diagnostic_prompts:
                sample = generate_greedy_sample(
                    self.model,
                    self.tokenizer,
                    prompt,
                    max_new_tokens=cfg.diagnostic_max_new_tokens,
                )
                diagnostic_samples.append(sample)

        wall_seconds = time.perf_counter() - session_wall_start
        session_avg_tok_s = (
            float(session_tokens) / session_train_seconds if session_train_seconds > 0.0 else 0.0
        )
        cum_avg_tok_s = (
            float(self.tokens_seen) / self.elapsed_train_seconds
            if self.elapsed_train_seconds > 0.0
            else 0.0
        )

        # Recupera eval inicial de paso 0 si esta sesión fue una reanudación
        initial_eval_dict: dict[str, Any] | None = (
            self.initial_eval.to_dict() if self.initial_eval else None
        )
        if initial_eval_dict is None and self.tracker.metrics_path.exists():
            import json as _json

            with self.tracker.metrics_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = _json.loads(line)
                    if rec.get("event") == "eval" and rec.get("step") == 0:
                        initial_eval_dict = {
                            k: rec[k]
                            for k in (
                                "val_es_loss",
                                "val_es_ppl",
                                "val_en_loss",
                                "val_en_ppl",
                                "val_mean_loss",
                                "val_mean_ppl",
                                "eval_seconds",
                            )
                            if k in rec
                        }
                        break

        summary: dict[str, Any] = {
            "experiment_id": self.tracker.experiment_id,
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": meta["git_commit"],
            "model_name": self.model.config.name,
            "parameters": self.model.count_parameters(),
            "optimizer_stats": self.optim_stats,
            "seed": self.seed,
            "stop_reason": self._stop_reason,
            "finished_target_steps": self.global_step >= cfg.max_steps,
            "global_step": self.global_step,
            "max_steps": cfg.max_steps,
            "tokens_seen": self.tokens_seen,
            "tokens_per_step": cfg.tokens_per_step,
            "session_steps": session_steps,
            "session_tokens": session_tokens,
            "session_wall_seconds": round(wall_seconds, 2),
            "session_train_seconds": round(session_train_seconds, 2),
            "cumulative_train_seconds": round(self.elapsed_train_seconds, 2),
            "session_avg_tokens_per_sec": round(session_avg_tok_s, 2),
            "avg_tokens_per_sec": round(cum_avg_tok_s, 2),
            "first_session_train_loss": round(step_losses[0], 6) if step_losses else None,
            "last_train_loss": (
                round(self.last_train_loss, 6) if self.last_train_loss is not None else None
            ),
            "initial_eval": initial_eval_dict,
            "last_eval": self.last_eval.to_dict() if self.last_eval else None,
            "best_val_loss": (
                round(self.best_val_loss, 6) if math.isfinite(self.best_val_loss) else None
            ),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "diagnostic_samples": diagnostic_samples,
            "hardware_snapshot": meta["hardware_snapshot"],
        }
        self.tracker.write_summary(summary)
        return summary
