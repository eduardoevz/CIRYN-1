"""Registrador local de experimentos para trazabilidad científica (Regla 8 y Regla 9)."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ciryn.utils.hardware import collect_hardware_snapshot

MAX_DIRTY_FILES_LISTED = 20


def get_git_commit(repo_root: Path) -> str:
    """Devuelve el hash de commit actual del repositorio o `'unknown'` si no aplica."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def get_git_dirty_files(repo_root: Path, *, exclude: Path | None = None) -> list[str] | None:
    """Lista los archivos sin confirmar del repositorio o `None` si no se puede consultar.

    `exclude` omite una carpeta: el propio directorio del experimento no cuenta como cambio.
    """
    command = ["git", "-c", "core.quotepath=off", "status", "--porcelain", "--", "."]
    if exclude is not None and exclude.resolve().is_relative_to(repo_root.resolve()):
        relative = exclude.resolve().relative_to(repo_root.resolve()).as_posix()
        command.append(f":(exclude){relative}")
    try:
        result = subprocess.run(
            command,
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return None
    return result.stdout.splitlines() if result.returncode == 0 else None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid4().hex[:8]}"
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class ExperimentTracker:
    """Administra el directorio `experiments/<EXP-ID>/` con métricas JSONL y resumen."""

    def __init__(
        self,
        experiments_root: Path,
        experiment_id: str,
        *,
        repo_root: Path | None = None,
        allow_dirty: bool = True,
    ) -> None:
        self.experiment_id = experiment_id
        self.exp_dir = (experiments_root / experiment_id).resolve()
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.exp_dir / "metrics.jsonl"
        self.summary_path = self.exp_dir / "summary.json"
        self.repo_root = repo_root
        self.allow_dirty = allow_dirty

    def record_metadata(self, config_resolved: dict[str, Any]) -> dict[str, Any]:
        """Persiste configuración, commit, estado del árbol Git y hardware del experimento.

        Con `allow_dirty=False` (corridas oficiales) exige un árbol Git limpio y verificable.
        """
        dirty_files = (
            get_git_dirty_files(self.repo_root, exclude=self.exp_dir)
            if self.repo_root is not None
            else None
        )
        git_dirty = bool(dirty_files) if dirty_files is not None else None
        if not self.allow_dirty and git_dirty is not False:
            detail = (
                "no se pudo consultar Git"
                if dirty_files is None
                else f"{len(dirty_files)} archivos sin confirmar: {', '.join(dirty_files[:5])}"
            )
            raise RuntimeError(f"La corrida oficial exige un árbol Git limpio ({detail}).")

        _atomic_write_json(self.exp_dir / "config_resolved.json", config_resolved)

        commit = get_git_commit(self.repo_root) if self.repo_root is not None else "unknown"
        (self.exp_dir / "git_commit.txt").write_text(
            f"{commit}\n", encoding="utf-8", newline="\n"
        )
        _atomic_write_json(
            self.exp_dir / "metadata.json",
            {
                "experiment_id": self.experiment_id,
                "git_commit": commit,
                "git_dirty": git_dirty,
                "git_dirty_files_total": len(dirty_files) if dirty_files is not None else None,
                "git_dirty_files": (dirty_files or [])[:MAX_DIRTY_FILES_LISTED],
            },
        )

        hw_snap = collect_hardware_snapshot().to_dict()
        hw_snap["recorded_at_utc"] = datetime.now(UTC).isoformat()
        _atomic_write_json(self.exp_dir / "hardware_snapshot.json", hw_snap)
        return {"git_commit": commit, "git_dirty": git_dirty, "hardware_snapshot": hw_snap}

    def log_metric(self, record: dict[str, Any]) -> None:
        """Añade un registro JSONL con flush inmediato para tolerancia a cortes."""
        enriched = {"timestamp_utc": datetime.now(UTC).isoformat(), **record}
        line = json.dumps(enriched, ensure_ascii=False)
        with self.metrics_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()

    def write_summary(self, summary: dict[str, Any]) -> Path:
        """Persiste atómicamente `summary.json` del experimento."""
        _atomic_write_json(self.summary_path, summary)
        return self.summary_path
