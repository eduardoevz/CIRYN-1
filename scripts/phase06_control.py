"""Controlador de sesiones para Fase 06 (arranque/reanudación, parada segura, estado y backup)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ciryn.config import load_project_config
from ciryn.training import (
    DEFAULT_STOP_FILENAME,
    StopFlagController,
    is_pid_running,
    list_step_checkpoints,
    read_active_lock,
    resolve_checkpoint_path,
    verify_checkpoint_integrity,
)

DEFAULT_EXPERIMENT_ID = "EXP-06-PRETRAIN-SMALL-001"
DEFAULT_BASE_CONFIG = Path("configs/base.yaml")
DEFAULT_MODEL_CONFIG = Path("configs/model/small_10m.yaml")
DEFAULT_TRAIN_CONFIG = Path("configs/train/pretrain_small_v1.yaml")
DRIVE_PRETRAIN_PARENT_ID = "1WKevenCkflVnJskAsnFTiIFTGg639Avs"
ESTIMATED_FALLBACK_TOK_S = 1525.18  # Medido en EXP-05-BENCH-SMALL (B=2, T=512, accum=32, 4h)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_metrics_snapshot(exp_dir: Path) -> dict[str, Any]:
    """Lee el último paso registrado y la última evaluación sin bloquear el archivo."""
    snap: dict[str, Any] = {
        "last_step": 0,
        "tokens_seen": 0,
        "last_train_loss": None,
        "last_tok_per_sec": None,
        "last_rss_mb": None,
        "last_eval": None,
        "summary": None,
    }
    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            snap["summary"] = summary
            snap["last_step"] = int(summary.get("global_step", 0))
            snap["tokens_seen"] = int(summary.get("tokens_seen", 0))
            snap["last_train_loss"] = summary.get("last_train_loss")
            snap["last_tok_per_sec"] = summary.get("avg_tokens_per_sec")
            snap["last_eval"] = summary.get("last_eval")
        except (OSError, ValueError, TypeError):
            pass

    metrics_path = exp_dir / "metrics.jsonl"
    if metrics_path.exists():
        try:
            with metrics_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    ev = rec.get("event")
                    if ev == "train_step":
                        step = int(rec.get("step", 0))
                        if step >= snap["last_step"]:
                            snap["last_step"] = step
                            snap["tokens_seen"] = int(rec.get("tokens_seen", snap["tokens_seen"]))
                            snap["last_train_loss"] = rec.get("train_loss")
                            snap["last_tok_per_sec"] = rec.get("tokens_per_sec")
                            snap["last_rss_mb"] = rec.get("rss_mb")
                    elif ev == "eval":
                        snap["last_eval"] = rec
        except (OSError, ValueError, TypeError):
            pass
    return snap


def _has_existing_checkpoint(checkpoint_root: Path) -> bool:
    if (checkpoint_root / "latest_checkpoint.txt").exists():
        return True
    return len(list_step_checkpoints(checkpoint_root)) > 0


def _progress_bar(ratio: float, width: int = 30) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _print_header(title: str) -> None:
    print("=" * 72)
    print(f"  CIRYN-1 — {title}")
    print("=" * 72)


def cmd_preflight(args: argparse.Namespace) -> int:
    repo = _repo_root()
    cfg = load_project_config(
        repo / DEFAULT_BASE_CONFIG,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.training is not None and cfg.model is not None

    ckpt_root = cfg.paths.checkpoint_dir / args.experiment_id
    exp_dir = cfg.paths.experiments_dir / args.experiment_id

    _print_header(f"CONTROL DE ENTRENAMIENTO FASE 06 ({args.experiment_id})")

    active = read_active_lock(ckpt_root)
    if active is not None:
        print(f"\n[AVISO] El entrenamiento YA ESTÁ EN EJECUCIÓN (PID {active.pid}).")
        print(f"        Iniciado (UTC): {active.started_at_utc}")
        print("        No se abrió una segunda sesión para proteger los checkpoints.")
        print("        Usa VER_PROGRESO_FASE06.bat para consultar avance o")
        print("        DETENER_ENTRENAMIENTO_FASE06.bat para pausarlo con seguridad.\n")
        return 2

    train_bin = (repo / cfg.training.tokenized_dir / "train.bin").resolve()
    tok_json = (repo / cfg.training.tokenizer_dir / "tokenizer.json").resolve()
    if not train_bin.exists():
        print(f"\n[ERROR] No se encontró el dataset tokenizado: {train_bin}")
        return 1
    if not tok_json.exists():
        print(f"\n[ERROR] No se encontró el tokenizador congelado: {tok_json}")
        return 1

    snap = _load_metrics_snapshot(exp_dir)
    max_steps = cfg.training.max_steps
    total_tokens = cfg.training.total_planned_tokens
    cur_step = int(snap["last_step"])
    cur_tokens = int(snap["tokens_seen"])
    pct = (float(cur_step) / float(max_steps)) * 100.0 if max_steps > 0 else 0.0

    if cur_step >= max_steps:
        print(f"\n[COMPLETADO] {args.experiment_id} ya alcanzó los {max_steps:,} pasos")
        print(f"             ({cur_tokens / 1e6:.2f}M / {total_tokens / 1e6:.2f}M tokens).")
        print("             ¡Listo para verificación final y cierre de Fase 06!\n")
        return 3

    has_ckpt = _has_existing_checkpoint(ckpt_root)
    mode_label = (
        "REANUDACIÓN AUTOMÁTICA (--resume latest + SHA-256)"
        if has_ckpt
        else "SESIÓN INICIAL DESDE PASO 0 (semilla 42)"
    )
    print(f"  Modelo   : {cfg.model.name} ({cfg.model.expected_parameters():,} parámetros)")
    print(f"  Progreso : {_progress_bar(cur_step / max_steps)} {pct:5.2f}%")
    print(f"  Pasos    : {cur_step:,} / {max_steps:,} ({cur_tokens / 1e6:.2f}M / 212.01M tokens)")
    print(f"  Modo     : {mode_label}")
    print("-" * 72)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    repo = _repo_root()
    cfg = load_project_config(
        repo / DEFAULT_BASE_CONFIG,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.training is not None

    ckpt_root = cfg.paths.checkpoint_dir / args.experiment_id
    exp_dir = cfg.paths.experiments_dir / args.experiment_id

    active = read_active_lock(ckpt_root)
    if active is not None:
        print(f"\n[AVISO] Ya existe una sesión activa (PID {active.pid}). Abortando duplicado.")
        return 2

    snap_before = _load_metrics_snapshot(exp_dir)
    if int(snap_before["last_step"]) >= cfg.training.max_steps:
        print(f"\n[COMPLETADO] {args.experiment_id} ya terminó todos sus pasos.")
        return 0

    cmd: list[str] = [
        sys.executable,
        str(repo / "scripts" / "train.py"),
        "--model-config",
        str(args.model_config),
        "--config",
        str(args.config),
        "--experiment-id",
        args.experiment_id,
        "--max-session-minutes",
        str(args.minutes),
        "--threads",
        str(args.threads),
    ]
    if args.max_session_steps is not None:
        cmd.extend(["--max-session-steps", str(args.max_session_steps)])

    resuming = _has_existing_checkpoint(ckpt_root)
    if resuming:
        cmd.extend(["--resume", "latest"])

    print(
        f"\n[INICIO] Lanzando bloque de {args.minutes:.0f} min | {args.threads} hilos CPU | "
        f"{'REANUDANDO desde latest' if resuming else 'ARRANCANDO paso 0'}"
    )
    print(
        "[INFO]   Para detener con seguridad antes de apagar la PC, haz doble clic en:\n"
        "         control_entrenamiento\\DETENER_ENTRENAMIENTO_FASE06.bat\n"
    )

    proc = subprocess.run(cmd, cwd=repo, check=False)

    print("\n" + "=" * 72)
    if proc.returncode == 0:
        snap_after = _load_metrics_snapshot(exp_dir)
        step_now = int(snap_after["last_step"])
        tok_now = int(snap_after["tokens_seen"])
        pct_now = (float(step_now) / float(cfg.training.max_steps)) * 100.0
        print("  SESIÓN FINALIZADA Y GUARDADA CON SEGURIDAD")
        print(
            f"  Progreso actual: {step_now:,} / {cfg.training.max_steps:,} pasos ({pct_now:.2f}%)"
        )
        total_m = cfg.training.total_planned_tokens / 1e6
        print(f"  Tokens vistos  : {tok_now / 1e6:.2f}M / {total_m:.2f}M")

        reached = [m for m in cfg.training.milestone_steps if step_now >= m]
        if reached:
            print(f"  Hitos protegidos alcanzados: {', '.join(f'step_{m:08d}' for m in reached)}")
            print("  Recuerda respaldar los hitos nuevos en Google Drive (Regla 18).")
    else:
        print(f"  [ALERTA] La sesión terminó con código de salida {proc.returncode}.")
        print("           Revisa logs\\EXP-06-PRETRAIN-SMALL-001.jsonl antes de continuar.")
    print("=" * 72)
    return int(proc.returncode)


def cmd_stop(args: argparse.Namespace) -> int:
    repo = _repo_root()
    cfg = load_project_config(
        repo / DEFAULT_BASE_CONFIG,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    ckpt_root = cfg.paths.checkpoint_dir / args.experiment_id
    stop_ctrl = StopFlagController(ckpt_root / DEFAULT_STOP_FILENAME)

    _print_header(f"PARADA SEGURA FASE 06 ({args.experiment_id})")

    active = read_active_lock(ckpt_root)
    if active is None:
        stop_ctrl.clear()
        print("\n[OK] No hay ningún entrenamiento activo en este momento.")
        print("     Puedes apagar o reiniciar tu computadora con total seguridad.\n")
        return 0

    print(f"\n[SEÑAL] Entrenamiento activo detectado (PID {active.pid}).")
    stop_ctrl.request_stop(reason="user_bat_stop")
    print("        Bandera STOP_REQUESTED.flag creada.")
    print("        Esperando a que termine el paso actual (~20-30 s) y guarde el checkpoint...")

    t0 = time.perf_counter()
    timeout_s = float(args.timeout)
    while time.perf_counter() - t0 < timeout_s:
        if not is_pid_running(active.pid) and read_active_lock(ckpt_root) is None:
            elapsed = time.perf_counter() - t0
            print(f"\n[OK] Proceso detenido limpiamente tras {elapsed:.1f} s.")
            if _has_existing_checkpoint(ckpt_root):
                latest_dir = resolve_checkpoint_path(ckpt_root, "latest")
                verify_checkpoint_integrity(latest_dir)
                print(f"[OK] Integridad SHA-256 verificada en {latest_dir.name}.")
            print("\n" + "=" * 72)
            print("  LISTO: ENTRENAMIENTO DETENIDO Y GUARDADO CON SEGURIDAD.")
            print("  Ya puedes apagar o reiniciar tu equipo sin perder progreso.")
            print("=" * 72 + "\n")
            return 0
        elapsed = time.perf_counter() - t0
        print(f"        ... esperando guardado seguro ({elapsed:.0f} s)", flush=True)
        time.sleep(2.0)

    print(
        f"\n[AVISO] El proceso (PID {active.pid}) aún sigue cerrando tras {timeout_s:.0f} s."
    )
    print("        NO lo cierres a la fuerza todavía; revisa la ventana de entrenamiento")
    print("        para confirmar que terminó de escribir el checkpoint.\n")
    return 1


def cmd_status(args: argparse.Namespace) -> int:
    repo = _repo_root()
    cfg = load_project_config(
        repo / DEFAULT_BASE_CONFIG,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.training is not None and cfg.model is not None

    ckpt_root = cfg.paths.checkpoint_dir / args.experiment_id
    exp_dir = cfg.paths.experiments_dir / args.experiment_id

    _print_header(f"ESTADO DEL ENTRENAMIENTO ({args.experiment_id})")

    active = read_active_lock(ckpt_root)
    if active is not None:
        print(
            f"  Estado         : ACTIVO (PID {active.pid} | hilos={active.threads} | "
            f"bloque={active.max_session_minutes} min)"
        )
        print(f"  Inicio sesión  : {active.started_at_utc}")
    else:
        print("  Estado         : DETENIDO (seguro para apagar o iniciar nueva sesión)")

    snap = _load_metrics_snapshot(exp_dir)
    max_steps = cfg.training.max_steps
    total_tokens = cfg.training.total_planned_tokens
    cur_step = int(snap["last_step"])
    cur_tokens = int(snap["tokens_seen"])
    ratio = float(cur_step) / float(max_steps) if max_steps > 0 else 0.0

    tok_s = float(snap["last_tok_per_sec"] or ESTIMATED_FALLBACK_TOK_S)
    rem_tokens = max(0, total_tokens - cur_tokens)
    rem_hours = ((float(rem_tokens) / max(tok_s, 1.0)) * 1.05) / 3600.0

    print(f"  Modelo         : {cfg.model.name} ({cfg.model.expected_parameters():,} parámetros)")
    print(f"  Progreso       : {_progress_bar(ratio)} {ratio * 100.0:6.2f}%")
    print(f"  Pasos          : {cur_step:,} / {max_steps:,}")
    print(f"  Tokens vistos  : {cur_tokens / 1e6:.2f}M / {total_tokens / 1e6:.2f}M")
    print(f"  Velocidad ref. : {tok_s:.1f} tok/s (restante estimado: ~{rem_hours:.1f} h)")

    if snap["last_train_loss"] is not None:
        print(f"  Últ. train_loss: {float(snap['last_train_loss']):.4f}")
    if snap["last_rss_mb"] is not None:
        print(f"  Última RAM RSS : {float(snap['last_rss_mb']):.1f} MB (límite 3,072 MB)")

    last_eval = snap["last_eval"]
    if isinstance(last_eval, dict):
        es_l = last_eval.get("val_es_loss", 0)
        es_p = last_eval.get("val_es_ppl", 0)
        en_l = last_eval.get("val_en_loss", 0)
        en_p = last_eval.get("val_en_ppl", 0)
        print(
            f"  Última eval    : step={last_eval.get('step', '?')} | "
            f"val_es={es_l:.4f} (PPL {es_p:.1f}) | "
            f"val_en={en_l:.4f} (PPL {en_p:.1f})"
        )

    step_ckpts = list_step_checkpoints(ckpt_root)
    ckpt_names = [p.name for _, p in step_ckpts]
    if (ckpt_root / "best").is_dir():
        ckpt_names.append("best")
    print(f"  Checkpoints    : {', '.join(ckpt_names) if ckpt_names else '(ninguno todavía)'}")

    milestone_parts = []
    for m in cfg.training.milestone_steps:
        m_tok = (m * cfg.training.tokens_per_step) / 1e6
        mark = "OK" if cur_step >= m else "--"
        milestone_parts.append(f"[{mark}] {m_tok:.0f}M (step {m})")
    print(f"  Hitos 212M     : {' | '.join(milestone_parts)}")
    print("=" * 72 + "\n")
    return 0


def _gdrive_executable() -> str:
    return shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"


def _gdrive_mkdir(name: str, parent_id: str) -> str:
    res = subprocess.run(
        [_gdrive_executable(), "mutate", "mkdir", name, "--parent", parent_id],
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"ID:\s*([A-Za-z0-9_-]+)", res.stdout)
    if match is None:
        raise RuntimeError(f"No se pudo leer el ID de carpeta creada en Drive: {res.stdout}")
    return match.group(1)


def cmd_backup_milestone(args: argparse.Namespace) -> int:
    repo = _repo_root()
    cfg = load_project_config(
        repo / DEFAULT_BASE_CONFIG,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    ckpt_root = cfg.paths.checkpoint_dir / args.experiment_id
    exp_dir = cfg.paths.experiments_dir / args.experiment_id

    target_dir = resolve_checkpoint_path(ckpt_root, args.milestone)
    verify_checkpoint_integrity(target_dir)
    print(f"[OK] Integridad SHA-256 verificada en {target_dir}")

    folder_label = f"{args.experiment_id}_{target_dir.name}"
    drive_folder_id = _gdrive_mkdir(folder_label, args.drive_parent_id)
    print(f"[OK] Carpeta creada en Google Drive: {folder_label} (ID: {drive_folder_id})")

    files_to_upload = [
        target_dir / "model.safetensors",
        target_dir / "checksums.json",
        target_dir / "config_resolved.json",
    ]
    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        files_to_upload.append(summary_path)

    for fpath in files_to_upload:
        subprocess.run(
            [_gdrive_executable(), "mutate", "upload", str(fpath), "--parent", drive_folder_id],
            check=True,
        )
    print(f"[OK] Respaldo verificado en Google Drive (carpeta ID: {drive_folder_id}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control operativo Fase 06 — CIRYN-1.")
    parser.add_argument("--experiment-id", type=str, default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="Comprueba si se puede arrancar/reanudar y muestra progreso.")

    p_start = sub.add_parser("start", help="Arranca o reanuda automáticamente un bloque de sesión.")
    p_start.add_argument("--minutes", type=float, default=180.0)
    p_start.add_argument("--threads", type=int, default=4)
    p_start.add_argument("--max-session-steps", type=int, default=None)

    p_stop = sub.add_parser("stop", help="Envía parada segura y espera guardado limpio.")
    p_stop.add_argument("--timeout", type=float, default=120.0)

    sub.add_parser("status", help="Muestra panel de solo lectura del avance actual.")

    p_bak = sub.add_parser("backup-milestone", help="Verifica SHA-256 y respalda hito en Drive.")
    p_bak.add_argument("--milestone", type=str, default="best")
    p_bak.add_argument("--drive-parent-id", type=str, default=DRIVE_PRETRAIN_PARENT_ID)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "preflight":
        return cmd_preflight(args)
    if args.command == "start":
        return cmd_start(args)
    if args.command == "stop":
        return cmd_stop(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "backup-milestone":
        return cmd_backup_milestone(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
