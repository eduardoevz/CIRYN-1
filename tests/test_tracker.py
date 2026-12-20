"""Pruebas de trazabilidad Git de los experimentos (Fase 16, L-16)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ciryn.training import ExperimentTracker

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="requiere Git")


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "código.py").write_text("a = 1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "inicial")
    return root


def _metadata(tracker: ExperimentTracker) -> dict[str, object]:
    data: dict[str, object] = json.loads(
        (tracker.exp_dir / "metadata.json").read_text(encoding="utf-8")
    )
    return data


def test_clean_tree_is_recorded_and_own_folder_does_not_count(repo: Path) -> None:
    tracker = ExperimentTracker(repo / "experiments", "EXP", repo_root=repo, allow_dirty=False)
    assert tracker.record_metadata({})["git_dirty"] is False
    # Reanudar: los archivos del propio experimento no ensucian el árbol.
    assert tracker.record_metadata({})["git_dirty"] is False
    assert _metadata(tracker)["git_dirty_files"] == []
    for path in tracker.exp_dir.iterdir():
        assert b"\r" not in path.read_bytes(), path.name


def test_dirty_tree_is_recorded_but_blocks_official_runs(repo: Path) -> None:
    (repo / "código.py").write_text("a = 2\n", encoding="utf-8")
    tracker = ExperimentTracker(repo / "experiments", "DEV", repo_root=repo)
    assert tracker.record_metadata({})["git_dirty"] is True
    assert "código.py" in str(_metadata(tracker)["git_dirty_files"])

    official = ExperimentTracker(repo / "experiments", "DEV", repo_root=repo, allow_dirty=False)
    with pytest.raises(RuntimeError, match="árbol Git limpio"):
        official.record_metadata({})


def test_unknown_git_state_is_not_reported_as_clean(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "exp", "NOGIT")
    assert tracker.record_metadata({})["git_dirty"] is None
    official = ExperimentTracker(tmp_path / "exp", "NOGIT", allow_dirty=False)
    with pytest.raises(RuntimeError, match="no se pudo consultar Git"):
        official.record_metadata({})
