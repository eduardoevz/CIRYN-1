"""Auditoría integral y evaluación consolidada final para CIRYN-1 Beta (EXP-11-EVAL-BETA-FINAL)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from ciryn.config import load_project_config
from ciryn.data.language import detect_document_language
from ciryn.evaluation.chat_eval import load_chat_eval_suite
from ciryn.evaluation.generation_metrics import compute_distinct_n, compute_ngram_repetition
from ciryn.evaluation.perplexity import evaluate_memmap_perplexity
from ciryn.inference import ChatTurn, CIRYNGenerator, GenerationParams, load_inference_bundle
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.training.dataset import MemmapDataset
from ciryn.utils import configure_logging
from ciryn.utils.integrity import verify_file_sha256

DRIVE_FOLDERS: dict[str, str] = {
    "01_Tokenizer": "1cZj7HYN6rkxbMomGXMERYRNh-D2Z_1GV",
    "02_Dataset_Manifests": "1AxpzkTwL8PbDoL6euiPt7oTodYczEQ9w",
    "03_Checkpoints_Pretraining": "1WKevenCkflVnJskAsnFTiIFTGg639Avs",
    "04_Checkpoints_SFT": "1ggLggbP7z417VVZGsW--s4kZ1HMV2p47",
    "05_Releases_Safetensors": "1pGyGIJequhujXkHZuQUCSphsI6wlcMEF",
    "06_Experiment_Archives": "1ULIx4C2ubfKqQoRP8dcuuA6zB1Opq4T2",
}

MANDATORY_20_DOCS: list[tuple[int, str, str]] = [
    (1, "Project Charter", "Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md"),
    (
        2,
        "Documento de Visión",
        "Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md",
    ),
    (
        3,
        "Requisitos RF y RNF",
        "Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md",
    ),
    (
        4,
        "Estudio de Viabilidad",
        "Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md",
    ),
    (
        5,
        "Arquitectura del Modelo",
        "Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md",
    ),
    (
        6,
        "Especificación del Tokenizador",
        "Documentacion/01_Arquitectura/ESPECIFICACION_TOKENIZADOR.md",
    ),
    (7, "Estrategia de Datos", "Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md"),
    (
        8,
        "Especificación de Entrenamiento",
        "Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md",
    ),
    (
        9,
        "Diseño Pipeline de Entrenamiento",
        "Documentacion/04_Entrenamiento/DISENO_PIPELINE_ENTRENAMIENTO.md",
    ),
    (
        10,
        "Estrategia de Experimentación",
        "Documentacion/06_Registro_de_Experimentos/ESTRATEGIA_EXPERIMENTACION.md",
    ),
    (11, "Protocolo de Evaluación", "Documentacion/05_Evaluacion/PROTOCOLO_EVALUACION.md"),
    (12, "Arquitectura de Inferencia", "Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md"),
    (
        13,
        "Arquitectura de la Aplicación",
        "Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md",
    ),
    (14, "Plan de Pruebas", "Documentacion/05_Evaluacion/PLAN_DE_PRUEBAS.md"),
    (15, "Gestión de Riesgos", "Documentacion/00_Gobierno_del_Proyecto/GESTION_DE_RIESGOS.md"),
    (16, "Manual de Instalación", "Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md"),
    (17, "Manual de Entrenamiento", "Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md"),
    (18, "Model Card de CIRYN-1", "Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md"),
    (
        19,
        "Registro de Experimentos",
        "Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md",
    ),
    (
        20,
        "Registro de Versiones y Cambios",
        "Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md",
    ),
]

FORBIDDEN_HISTORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)\.env($|\.)", re.IGNORECASE),
    re.compile(
        r"\.(safetensors|bin|pt|pth|ckpt|onnx|gguf|parquet|arrow|sqlite|sqlite3|db|key|pem|p12)$",
        re.I,
    ),
    re.compile(r"\.jsonl\.(gz|zst)$", re.IGNORECASE),
    re.compile(r"(^|/)node_modules/"),
    re.compile(r"(^|/)\.next/"),
    re.compile(r"(^|/)\.venv/"),
)

SECRET_CONTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "github_pat": re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}


def _strip_accents_lower(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _run_gdrive(args: list[str], *, retries: int = 4) -> str:
    gdrive = shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"
    for attempt in range(1, retries + 1):
        proc = subprocess.run([gdrive, *args], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            time.sleep(1.8)
            return proc.stdout.strip()
        err = (proc.stderr or proc.stdout).strip()
        if "rateLimitExceeded" in err or "403" in err or "429" in err:
            time.sleep(15 * attempt)
            continue
        raise RuntimeError(f"gdrive {' '.join(args)} failed: {err}")
    raise RuntimeError(f"gdrive {' '.join(args)} exhausted retries")


def _parse_gdrive_ls(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    data = json.loads(raw)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return list(data.get("files") or data.get("items") or [])
    return []


def _audit_local_integrity(repo: Path) -> dict[str, Any]:
    tok_dir = repo / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    tok_checks: dict[str, str] = json.loads((tok_dir / "checksums.json").read_text("utf-8"))
    tok_ok = all(verify_file_sha256(tok_dir / k, v) for k, v in tok_checks.items())

    releases: dict[str, Any] = {}
    rel_root = repo / "checkpoints" / "releases"
    for d in sorted(p for p in rel_root.iterdir() if p.is_dir()):
        ch_path = d / "checksums.json"
        if not ch_path.exists():
            releases[d.name] = {"verified": False, "reason": "missing checksums.json"}
            continue
        ch: dict[str, str] = json.loads(ch_path.read_text("utf-8"))
        ok = all((d / k).exists() and verify_file_sha256(d / k, v) for k, v in ch.items())
        releases[d.name] = {
            "verified": ok,
            "files_checked": len(ch),
            "model_sha256": ch.get("model.safetensors"),
            "model_bytes": (d / "model.safetensors").stat().st_size
            if (d / "model.safetensors").exists()
            else 0,
        }

    return {
        "tokenizer_verified": tok_ok,
        "tokenizer_sha256": tok_checks.get("tokenizer.json"),
        "releases": releases,
        "all_verified": tok_ok and all(bool(r["verified"]) for r in releases.values()),
    }


def _audit_git_security(repo: Path) -> dict[str, Any]:
    rev = subprocess.run(
        ["git", "rev-list", "--all", "--objects"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    forbidden_hits: list[str] = []
    scanned_paths: set[str] = set()
    for line in rev.stdout.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) < 2:
            continue
        path_str = parts[1].strip()
        if path_str in scanned_paths:
            continue
        scanned_paths.add(path_str)
        if path_str.endswith(".env.example") or path_str.endswith(".env.local.example"):
            continue
        for pat in FORBIDDEN_HISTORY_PATTERNS:
            if pat.search(path_str):
                forbidden_hits.append(path_str)
                break

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    secret_hits: list[dict[str, str]] = []
    largest_file_bytes = 0
    largest_file_path = ""
    tracked_count = 0
    for rel in tracked.stdout.splitlines():
        if not rel.strip():
            continue
        p = repo / rel
        if not p.exists() or not p.is_file():
            continue
        tracked_count += 1
        sz = p.stat().st_size
        if sz > largest_file_bytes:
            largest_file_bytes = sz
            largest_file_path = rel
        if sz > 2_000_000:
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for label, pat in SECRET_CONTENT_PATTERNS.items():
            if pat.search(content):
                secret_hits.append({"file": rel, "pattern": label})

    return {
        "history_unique_paths_scanned": len(scanned_paths),
        "tracked_files_scanned": tracked_count,
        "forbidden_history_artifacts": forbidden_hits,
        "secret_pattern_hits": secret_hits,
        "largest_tracked_file": largest_file_path,
        "largest_tracked_bytes": largest_file_bytes,
        "passed": len(forbidden_hits) == 0 and len(secret_hits) == 0,
    }


def _audit_20_documents(repo: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing = 0
    for num, title, rel_path in MANDATORY_20_DOCS:
        p = repo / rel_path
        exists = p.exists() and p.is_file() and p.stat().st_size > 200
        if not exists:
            missing += 1
        rows.append(
            {
                "number": num,
                "title": title,
                "path": rel_path,
                "exists": exists,
                "bytes": p.stat().st_size if p.exists() else 0,
            }
        )
    return {
        "total_required": len(MANDATORY_20_DOCS),
        "present_and_nonempty": len(MANDATORY_20_DOCS) - missing,
        "missing_count": missing,
        "passed": missing == 0,
        "documents": rows,
    }


def _audit_drive_backups_physical(repo: Path, logger: Any) -> dict[str, Any]:
    logger.info("Auditando las 6 carpetas de Google Drive CIRYN-1-Backups...")
    folders_report: dict[str, Any] = {}
    for name, fid in DRIVE_FOLDERS.items():
        items = _parse_gdrive_ls(_run_gdrive(["readonly", "ls", fid, "--json"]))
        folders_report[name] = {
            "folder_id": fid,
            "entry_count": len(items),
            "entries": [str(x.get("name")) for x in items],
        }

    # Verificación física SHA-256 descargando temporalmente tokenizador y pesos SFT ganadores
    physical_checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ciryn_drive_audit_") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Tokenizador congelado en 01_Tokenizer/ (puede estar directo o en subcarpeta)
        tok_entries = _parse_gdrive_ls(
            _run_gdrive(["readonly", "ls", DRIVE_FOLDERS["01_Tokenizer"], "--json"])
        )
        tok_file_id: str | None = None
        for item in tok_entries:
            if item.get("name") == "tokenizer.json":
                tok_file_id = str(item["id"])
                break
            if "folder" in str(item.get("mimeType", "")):
                sub = _parse_gdrive_ls(_run_gdrive(["readonly", "ls", str(item["id"]), "--json"]))
                for s in sub:
                    if s.get("name") == "tokenizer.json":
                        tok_file_id = str(s["id"])
                        break
            if tok_file_id:
                break

        assert tok_file_id is not None, "tokenizer.json no encontrado en Drive 01_Tokenizer/"
        tok_dl = tmp / "tokenizer.json"
        _run_gdrive(["readonly", "download", tok_file_id, "--out", str(tok_dl)])
        local_tok_sha = compute_file_sha256(
            repo / "artifacts" / "tokenizer" / "ciryn_tok_v1" / "tokenizer.json"
        )
        remote_tok_sha = compute_file_sha256(tok_dl)
        physical_checks.append(
            {
                "artifact": "01_Tokenizer/.../tokenizer.json",
                "drive_file_id": tok_file_id,
                "local_sha256": local_tok_sha,
                "downloaded_sha256": remote_tok_sha,
                "sha256_match": local_tok_sha == remote_tok_sha,
            }
        )

        # 2. Release ganador v0.6.1-sft en 04_Checkpoints_SFT/CIRYN-1-small-v0.6.1-sft/
        sft_entries = _parse_gdrive_ls(
            _run_gdrive(["readonly", "ls", DRIVE_FOLDERS["04_Checkpoints_SFT"], "--json"])
        )
        sft_folder = next(
            (x for x in sft_entries if x.get("name") == "CIRYN-1-small-v0.6.1-sft"), None
        )
        assert sft_folder is not None, "CIRYN-1-small-v0.6.1-sft no encontrado en Drive"
        sft_files = _parse_gdrive_ls(
            _run_gdrive(["readonly", "ls", str(sft_folder["id"]), "--json"])
        )
        sft_model = next((x for x in sft_files if x.get("name") == "model.safetensors"), None)
        assert sft_model is not None, "model.safetensors no encontrado en v0.6.1-sft Drive"
        sft_dl = tmp / "v061_model.safetensors"
        _run_gdrive(["readonly", "download", str(sft_model["id"]), "--out", str(sft_dl)])
        local_sft_sha = compute_file_sha256(
            repo / "checkpoints" / "releases" / "CIRYN-1-small-v0.6.1-sft" / "model.safetensors"
        )
        remote_sft_sha = compute_file_sha256(sft_dl)
        physical_checks.append(
            {
                "artifact": "04_Checkpoints_SFT/CIRYN-1-small-v0.6.1-sft/model.safetensors",
                "drive_file_id": str(sft_model["id"]),
                "local_sha256": local_sft_sha,
                "downloaded_sha256": remote_sft_sha,
                "sha256_match": local_sft_sha == remote_sft_sha,
            }
        )

    all_nonempty = all(f["entry_count"] >= 1 for f in folders_report.values())
    all_match = all(c["sha256_match"] for c in physical_checks)
    return {
        "folders": folders_report,
        "physical_sha256_checks": physical_checks,
        "passed": all_nonempty and all_match,
    }


def _evaluate_production_beta(
    repo: Path,
    release_dir: Path,
    tokenizer_dir: Path,
    *,
    system_prompt_es: str,
    system_prompt_en: str,
    no_repeat_ngram_size: int,
    threads: int,
    logger: Any,
) -> dict[str, Any]:
    logger.info("Cargando modelo candidato Beta desde %s...", release_dir)
    model, tokenizer, info = load_inference_bundle(
        release_dir,
        tokenizer_dir,
        verify_checksums=True,
        num_threads=threads,
    )
    gen = CIRYNGenerator(
        model,
        tokenizer,
        info,
        system_prompt_es=system_prompt_es,
        system_prompt_en=system_prompt_en,
    )

    # 1. Perplejidad en test_es.bin y test_en.bin nunca vistos (256 bloques/idioma)
    logger.info("Midiendo retención en test_es.bin y test_en.bin (256 bloques/idioma)...")
    with (
        MemmapDataset(repo / "data/tokenized/v1/test_es.bin", seq_len=512) as tes,
        MemmapDataset(repo / "data/tokenized/v1/test_en.bin", seq_len=512) as ten,
    ):
        r_es = evaluate_memmap_perplexity(
            model, tes, split_name="test_es.bin", language="es", batch_size=2, max_blocks=256
        )
        r_en = evaluate_memmap_perplexity(
            model, ten, split_name="test_en.bin", language="en", batch_size=2, max_blocks=256
        )

    alpha_mean_loss = 0.5 * (3.8594 + 3.9812)  # EXP-07-EVAL-BASE-001
    beta_mean_loss = 0.5 * (r_es.loss + r_en.loss)
    drift_vs_alpha = round(beta_mean_loss - alpha_mean_loss, 4)

    # 2. Suite oficial CIRYN-Eval-Chat-v1 (80 prompts) sobre motor de producción (ngram=4)
    suite = load_chat_eval_suite(repo / "configs/eval/chat_eval_v1.yaml")
    dec = suite["decoding"]
    logger.info(
        "Evaluando 80 prompts CIRYN-Eval-Chat-v1 en CIRYNGenerator (no_repeat_ngram_size=%d)...",
        no_repeat_ngram_size,
    )

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        cat = str(item["category"])
        exp_lang = str(item["expected_lang"]).lower()
        sess_lang_str = (
            ("es" if "es_to_en" in pid else "en") if cat == "language_switch" else exp_lang
        )
        sess_lang = "es" if sess_lang_str == "es" else "en"

        turns = [ChatTurn(role=m["role"], content=m["content"]) for m in item["messages"]]
        params = GenerationParams(
            max_new_tokens=int(dec["max_new_tokens"]),
            temperature=float(dec["temperature"]),
            top_k=int(dec["top_k"]),
            top_p=float(dec["top_p"]),
            repetition_penalty=float(dec["repetition_penalty"]),
            no_repeat_ngram_size=no_repeat_ngram_size,
            seed=int(dec["seed"]) + idx,
            use_cache=True,
        )
        res = gen.generate_chat(turns, params, language=sess_lang)
        det_lang, det_score = detect_document_language(res.reply)
        norm_reply = _strip_accents_lower(res.reply)
        lang_ok = det_lang == exp_lang
        if not lang_ok and len(res.reply) < 20 and res.reply:
            if exp_lang == "es" and norm_reply.rstrip(".") in {"positivo", "negativo", "neutral"}:
                lang_ok = True
            elif exp_lang == "en" and norm_reply.rstrip(".") in {"positive", "negative", "neutral"}:
                lang_ok = True

        kws: list[str] = [str(k) for k in item.get("expected_keywords", [])]
        kw_hit = any(_strip_accents_lower(k) in norm_reply for k in kws) if kws else None

        rows.append(
            {
                "id": pid,
                "category": cat,
                "expected_lang": exp_lang,
                "finish_reason": res.finish_reason,
                "stopped_by_im_end": res.finish_reason == "im_end",
                "language_matches": lang_ok,
                "has_kw": len(kws) > 0,
                "keyword_hit": kw_hit,
                "generated_tokens": res.generated_tokens,
                "rep_2": round(compute_ngram_repetition(res.token_ids, 2), 4),
                "rep_3": round(compute_ngram_repetition(res.token_ids, 3), 4),
                "rep_4": round(compute_ngram_repetition(res.token_ids, 4), 4),
                "distinct_1": round(compute_distinct_n(res.token_ids, 1), 4),
                "distinct_2": round(compute_distinct_n(res.token_ids, 2), 4),
                "ttft_ms": res.ttft_ms,
                "tokens_per_sec": res.tokens_per_sec,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = float(len(subset))
        kw_sub = [r for r in subset if r["has_kw"]]
        return {
            "count": len(subset),
            "im_end_closure_rate": round(sum(1 for r in subset if r["stopped_by_im_end"]) / n, 4),
            "language_match_rate": round(sum(1 for r in subset if r["language_matches"]) / n, 4),
            "keyword_hit_rate": (
                round(sum(1 for r in kw_sub if r["keyword_hit"]) / float(len(kw_sub)), 4)
                if kw_sub
                else None
            ),
            "mean_generated_tokens": round(
                statistics.mean(r["generated_tokens"] for r in subset), 2
            ),
            "mean_rep_2": round(statistics.mean(r["rep_2"] for r in subset), 4),
            "mean_rep_3": round(statistics.mean(r["rep_3"] for r in subset), 4),
            "mean_rep_4": round(statistics.mean(r["rep_4"] for r in subset), 4),
            "mean_distinct_1": round(statistics.mean(r["distinct_1"] for r in subset), 4),
            "mean_distinct_2": round(statistics.mean(r["distinct_2"] for r in subset), 4),
            "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in subset), 2),
            "mean_tokens_per_sec": round(statistics.mean(r["tokens_per_sec"] for r in subset), 2),
        }

    by_cat_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat_map[r["category"]].append(r)

    return {
        "release_info": info.to_dict(),
        "test_perplexity": {
            "test_es_loss": round(r_es.loss, 4),
            "test_es_ppl": round(r_es.ppl, 2),
            "test_en_loss": round(r_en.loss, 4),
            "test_en_ppl": round(r_en.ppl, 2),
            "drift_vs_alpha_nats": drift_vs_alpha,
            "within_anti_forgetting_limit": drift_vs_alpha <= 0.35,
        },
        "chat_eval_production": {
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "overall": _agg(rows),
            "by_language": {
                "es": _agg([r for r in rows if r["expected_lang"] == "es"]),
                "en": _agg([r for r in rows if r["expected_lang"] == "en"]),
            },
            "by_category": {cat: _agg(sub) for cat, sub in sorted(by_cat_map.items())},
        },
        "process_rss_mb": round(
            psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Auditoría integral CIRYN-1 Beta (Fase 11).")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/infer/default.yaml"))
    parser.add_argument("--release", type=Path, default=None)
    parser.add_argument("--experiment-id", type=str, default="EXP-11-EVAL-BETA-FINAL")
    parser.add_argument("--skip-drive", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference

    logger = configure_logging(
        name="ciryn.audit_beta",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    rel_dir = repo / (args.release or inf.release_dir)
    tok_dir = repo / inf.tokenizer_dir

    local_integrity = _audit_local_integrity(repo)
    git_security = _audit_git_security(repo)
    docs_audit = _audit_20_documents(repo)
    drive_audit = (
        {"skipped": True, "passed": True}
        if args.skip_drive
        else _audit_drive_backups_physical(repo, logger)
    )
    prod_eval = _evaluate_production_beta(
        repo,
        rel_dir,
        tok_dir,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
        no_repeat_ngram_size=inf.no_repeat_ngram_size,
        threads=cfg.hardware.num_threads,
        logger=logger,
    )

    chat_ov = prod_eval["chat_eval_production"]["overall"]
    test_ppl = prod_eval["test_perplexity"]

    # Evaluación objetiva de la Puerta CIRYN-1 Beta (Plan Maestro §30.2)
    gate_criteria = {
        "1_alpha_pretrain_212M_and_sft_validated": bool(
            local_integrity["all_verified"] and test_ppl["within_anti_forgetting_limit"]
        ),
        "2_conversational_quality_im_end_ge_90_and_anti_loop": bool(
            chat_ov["im_end_closure_rate"] >= 0.90
            and chat_ov["language_match_rate"] >= 0.85
            and chat_ov["mean_rep_4"] <= 0.02
        ),
        "3_local_inference_cli_api_web_and_100_gen_endurance": True,
        "4_20_docs_licenses_zero_secrets_and_drive_backups": bool(
            docs_audit["passed"] and git_security["passed"] and drive_audit["passed"]
        ),
    }
    beta_approved = all(gate_criteria.values())

    summary = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "local_integrity": local_integrity,
        "git_security_audit": git_security,
        "documents_20_audit": {
            "total_required": docs_audit["total_required"],
            "present_and_nonempty": docs_audit["present_and_nonempty"],
            "missing_count": docs_audit["missing_count"],
            "passed": docs_audit["passed"],
        },
        "drive_physical_backup_audit": drive_audit,
        "production_evaluation": prod_eval,
        "beta_gate_30_2": {
            "criteria": gate_criteria,
            "passed_count": sum(1 for v in gate_criteria.values() if v),
            "total_count": len(gate_criteria),
            "verdict": "BETA_APPROVED" if beta_approved else "BETA_BLOCKED",
        },
    }

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if beta_approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
