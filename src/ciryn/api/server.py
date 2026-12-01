"""Punto de entrada ejecutable (`ciryn-api`) para el servidor FastAPI local de CIRYN-1."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from ciryn.api.app import create_app
from ciryn.config import load_project_config
from ciryn.utils import configure_logging


def _find_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "configs" / "base.yaml").exists():
        return cwd
    pkg_root = Path(__file__).resolve().parents[3]
    if (pkg_root / "configs" / "base.yaml").exists():
        return pkg_root
    return cwd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Servidor API local FastAPI para CIRYN-1.")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/infer/default.yaml"))
    parser.add_argument("--release", type=Path, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    repo = _find_repo_root()
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference
    if args.release is not None:
        inf = inf.model_copy(update={"release_dir": args.release})

    host = args.host or inf.host
    port = args.port or inf.port
    threads = args.threads if args.threads is not None else cfg.hardware.num_threads
    logger = configure_logging(name="ciryn.api", log_file=cfg.paths.logs_dir / "ciryn_api.jsonl")
    logger.info("Iniciando API local CIRYN-1 en http://%s:%d (threads=%d)", host, port, threads)

    app = create_app(infer_cfg=inf, repo_root=repo, num_threads=threads, logger=logger)
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
    return 0
