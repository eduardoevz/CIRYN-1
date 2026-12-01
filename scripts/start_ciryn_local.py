"""Lanzador unificado local de CIRYN-1: FastAPI (127.0.0.1:8000) + Next.js (127.0.0.1:3000)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx


def _wait_for_api(url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            resp = httpx.get(url, timeout=1.5)
            if resp.status_code == 200 and resp.json().get("model_loaded"):
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inicia localmente el backend FastAPI y la aplicación Next.js de CIRYN-1."
    )
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=3000)
    parser.add_argument(
        "--mode",
        choices=("start", "dev"),
        default="start",
        help="'start' usa el build compilado ligero (recomendado R10.1); 'dev' modo desarrollo.",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    frontend_dir = repo / "frontend"
    npm_bin = shutil.which("npm") or shutil.which("npm.cmd")
    if npm_bin is None:
        print("Error: `npm` no se encontró en el PATH.", file=sys.stderr)
        return 1

    if args.mode == "start" and not (frontend_dir / ".next" / "BUILD_ID").exists():
        print("Construyendo frontend de producción (primera vez)...")
        subprocess.run([npm_bin, "run", "build"], cwd=frontend_dir, check=True)

    api_cmd = [
        sys.executable,
        str(repo / "scripts" / "run_api.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.api_port),
    ]
    web_cmd = [npm_bin, "run", args.mode, "--", "--port", str(args.web_port)]

    print(f"Iniciando API local CIRYN-1 en http://127.0.0.1:{args.api_port} ...")
    api_proc = subprocess.Popen(api_cmd, cwd=repo)
    web_proc: subprocess.Popen[bytes] | None = None

    try:
        health_url = f"http://127.0.0.1:{args.api_port}/health"
        if not _wait_for_api(health_url):
            print("Error: La API local no respondió a tiempo en /health.", file=sys.stderr)
            return 1

        print(f"API lista. Iniciando CIRYN-1 Studio en http://127.0.0.1:{args.web_port} ...")
        web_proc = subprocess.Popen(web_cmd, cwd=frontend_dir)
        print("Presiona Ctrl+C para detener ambos servicios limpiamente.")

        while True:
            if api_proc.poll() is not None or web_proc.poll() is not None:
                break
            time.sleep(0.5)
        return 0
    except KeyboardInterrupt:
        print("\nDeteniendo CIRYN-1 Local Studio...")
        return 0
    finally:
        for proc in (web_proc, api_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
