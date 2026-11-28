"""Paquete público del motor de entrenamiento autoregresivo de CIRYN-1 (Fase 05)."""

from ciryn.training.checkpoint import (
    CheckpointInfo,
    TrainingState,
    compute_file_sha256,
    list_step_checkpoints,
    load_training_checkpoint,
    prune_old_checkpoints,
    resolve_checkpoint_path,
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
from ciryn.training.tracker import ExperimentTracker, get_git_commit
from ciryn.training.trainer import (
    CIRYNTrainer,
    EvalResult,
    evaluate_split,
    generate_greedy_sample,
)

__all__ = [
    "CIRYNTrainer",
    "CheckpointInfo",
    "EvalResult",
    "ExperimentTracker",
    "MemmapDataset",
    "TrainingState",
    "build_adamw_optimizer",
    "collect_unique_trainable_params",
    "compute_cosine_warmup_lr",
    "compute_file_sha256",
    "evaluate_split",
    "generate_greedy_sample",
    "get_git_commit",
    "list_step_checkpoints",
    "load_training_checkpoint",
    "prune_old_checkpoints",
    "resolve_checkpoint_path",
    "save_training_checkpoint",
    "set_optimizer_lr",
    "verify_checkpoint_integrity",
]
