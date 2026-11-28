"""Control seguro de sesiones en Windows (lock PID, stop flag y anti-suspensión)."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

import psutil

DEFAULT_LOCK_FILENAME = "TRAINING_ACTIVE.lock"
DEFAULT_STOP_FILENAME = "STOP_REQUESTED.flag"

# Constantes Win32 SetThreadExecutionState
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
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


def is_pid_running(pid: int) -> bool:
    """Devuelve True si el proceso `pid` existe y está activo (no zombi)."""
    if pid <= 0:
        return False
    if not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        # En Windows, AccessDenied sobre un PID existente confirma que sigue vivo
        return True


@dataclass(frozen=True)
class ActiveSessionInfo:
    """Metadatos de una sesión de entrenamiento actualmente en ejecución."""

    pid: int
    experiment_id: str
    started_at_utc: str
    max_session_minutes: float | None = None
    threads: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def read_active_lock(checkpoint_root: Path) -> ActiveSessionInfo | None:
    """Lee el archivo lock; si el PID murió, limpia el lock huérfano automáticamente."""
    lock_path = checkpoint_root / DEFAULT_LOCK_FILENAME
    if not lock_path.exists():
        return None
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
        info = ActiveSessionInfo(
            pid=int(raw["pid"]),
            experiment_id=str(raw.get("experiment_id", "")),
            started_at_utc=str(raw.get("started_at_utc", "")),
            max_session_minutes=(
                float(raw["max_session_minutes"])
                if raw.get("max_session_minutes") is not None
                else None
            ),
            threads=int(raw["threads"]) if raw.get("threads") is not None else None,
        )
    except (OSError, ValueError, KeyError, TypeError):
        lock_path.unlink(missing_ok=True)
        return None

    if not is_pid_running(info.pid):
        lock_path.unlink(missing_ok=True)
        return None
    return info


class SessionLock:
    """Evita lanzar dos entrenamientos simultáneos sobre el mismo experimento."""

    def __init__(
        self,
        checkpoint_root: Path,
        *,
        experiment_id: str,
        max_session_minutes: float | None = None,
        threads: int | None = None,
    ) -> None:
        self.checkpoint_root = checkpoint_root.resolve()
        self.lock_path = self.checkpoint_root / DEFAULT_LOCK_FILENAME
        self.experiment_id = experiment_id
        self.max_session_minutes = max_session_minutes
        self.threads = threads
        self._acquired = False

    def acquire(self) -> ActiveSessionInfo:
        """Adquiere el bloqueo o lanza `RuntimeError` si otra sesión viva lo posee."""
        existing = read_active_lock(self.checkpoint_root)
        current_pid = os.getpid()
        if existing is not None and existing.pid != current_pid:
            raise RuntimeError(
                f"Ya existe una sesión activa para {existing.experiment_id} "
                f"(PID {existing.pid}, iniciada {existing.started_at_utc}). "
                "Detén esa sesión primero antes de iniciar otra."
            )
        info = ActiveSessionInfo(
            pid=current_pid,
            experiment_id=self.experiment_id,
            started_at_utc=datetime.now(UTC).isoformat(),
            max_session_minutes=self.max_session_minutes,
            threads=self.threads,
        )
        _atomic_write_json(self.lock_path, info.to_dict())
        self._acquired = True
        return info

    def release(self) -> None:
        """Libera el lock solo si pertenece al proceso actual."""
        if not self._acquired:
            return
        try:
            if self.lock_path.exists():
                raw = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if int(raw.get("pid", -1)) == os.getpid():
                    self.lock_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class StopFlagController:
    """Controlador de parada limpia basada en archivo bandera (100% seguro en Windows)."""

    def __init__(self, flag_path: Path) -> None:
        self.flag_path = flag_path.resolve()

    def clear(self) -> None:
        """Elimina cualquier bandera de parada residual."""
        self.flag_path.unlink(missing_ok=True)

    def request_stop(self, *, reason: str = "user_requested") -> Path:
        """Escribe atómicamente la señal de parada para que el entrenador cierre tras el paso."""
        _atomic_write_json(
            self.flag_path,
            {
                "requested_at_utc": datetime.now(UTC).isoformat(),
                "reason": reason,
                "requested_by_pid": os.getpid(),
            },
        )
        return self.flag_path

    def is_stop_requested(self) -> bool:
        """Comprueba si existe una solicitud de parada limpia pendiente."""
        return self.flag_path.exists()


class WindowsSleepInhibitor:
    """Evita que Windows suspenda el equipo mientras una sesión de entrenamiento está activa."""

    def __init__(self) -> None:
        self._active = False

    def __enter__(self) -> Self:
        if sys.platform == "win32":
            try:
                kernel32 = getattr(ctypes, "windll", None)
                if kernel32 is not None:
                    kernel32.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
                    self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._active and sys.platform == "win32":
            try:
                kernel32 = getattr(ctypes, "windll", None)
                if kernel32 is not None:
                    kernel32.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
            except Exception:
                pass
            finally:
                self._active = False
