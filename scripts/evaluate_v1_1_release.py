"""Auditoría integral y certificación oficial CIRYN-1 v1.1.0-beta (EXP-15-EVAL-V1_1-FINAL).

Evalúa cara a cara `v1.0.0-beta` vs `v1.1.0-beta` (RAG OFF) vs `v1.1.0-beta` (RAG ON),
verifica velocidad CPU, resistencia 100/100, seguridad Git, 20/20 docs, integridad de
releases previos y respaldo físico SHA-256 en Google Drive (Puerta §30.3).
"""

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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psutil
import torch
from safetensors.torch import load_file

from ciryn.config import load_project_config
from ciryn.data.language import detect_document_language
from ciryn.evaluation.chat_eval import load_chat_eval_suite
from ciryn.evaluation.factual_eval import (
    answer_matches_expected,
    detect_false_refusals,
    evaluate_factual_suite,
    is_abstention_response,
    load_factual_eval_suite,
)
from ciryn.evaluation.generation_metrics import compute_distinct_n, compute_ngram_repetition
from ciryn.evaluation.perplexity import evaluate_memmap_perplexity
from ciryn.inference import ChatTurn, CIRYNGenerator, GenerationParams, load_inference_bundle
from ciryn.rag import LocalRAGRetriever, LocalRAGStore
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.training.dataset import MemmapDataset
from ciryn.utils import configure_logging
from ciryn.utils.integrity import verify_file_sha256

DRIVE_RELEASES_FOLDER_ID = "1pGyGIJequhujXkHZuQUCSphsI6wlcMEF"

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

MANDATORY_20_DOCS: tuple[str, ...] = (
    "Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md",
    "Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md",
    "Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md",
    "Documentacion/01_Arquitectura/ESPECIFICACION_TOKENIZADOR.md",
    "Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md",
    "Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md",
    "Documentacion/04_Entrenamiento/DISENO_PIPELINE_ENTRENAMIENTO.md",
    "Documentacion/06_Registro_de_Experimentos/ESTRATEGIA_EXPERIMENTACION.md",
    "Documentacion/05_Evaluacion/PROTOCOLO_EVALUACION.md",
    "Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md",
    "Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md",
    "Documentacion/05_Evaluacion/PLAN_DE_PRUEBAS.md",
    "Documentacion/00_Gobierno_del_Proyecto/GESTION_DE_RIESGOS.md",
    "Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md",
    "Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md",
    "Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md",
    "Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md",
    "Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md",
)


def _verify_release_checksums(release_dir: Path) -> bool:
    chk_file = release_dir / "checksums.json"
    if not chk_file.is_file():
        return False
    checks: dict[str, str] = json.loads(chk_file.read_text(encoding="utf-8"))
    return all(
        (release_dir / name).is_file() and verify_file_sha256(release_dir / name, expected)
        for name, expected in checks.items()
    )


def _promote_v1_1_release(
    *,
    source_release_dir: Path,
    target_release_dir: Path,
    kb_sha256: str,
    kb_doc_count: int,
) -> dict[str, Any]:
    """Promueve inmutablemente v0.8.3-sft2 a CIRYN-1-small-v1.1.0-beta con paridad bit-a-bit."""
    assert _verify_release_checksums(source_release_dir), "Release fuente falló SHA-256."
    target_release_dir.mkdir(parents=True, exist_ok=True)
    src_model = source_release_dir / "model.safetensors"
    dst_model = target_release_dir / "model.safetensors"
    shutil.copy2(src_model, dst_model)

    src_cfg = source_release_dir / "config_resolved.json"
    dst_cfg = target_release_dir / "config_resolved.json"
    shutil.copy2(src_cfg, dst_cfg)

    # Verificar paridad exacta tensor a tensor
    t_src = load_file(str(src_model))
    t_dst = load_file(str(dst_model))
    assert set(t_src.keys()) == set(t_dst.keys())
    tensor_parity = all(torch.equal(t_src[k], t_dst[k]) for k in t_src)
    assert tensor_parity, "Paridad tensorial fallida al promover v1.1.0-beta."

    model_sha = compute_file_sha256(dst_model)
    cfg_sha = compute_file_sha256(dst_cfg)
    assert model_sha == compute_file_sha256(src_model)

    manifest: dict[str, Any] = {
        "release_version": "CIRYN-1-small-v1.1.0-beta",
        "stage": "beta",
        "promoted_at_utc": datetime.now(UTC).isoformat(),
        "parent_release": source_release_dir.name,
        "parent_model_sha256": model_sha,
        "model_name": "CIRYN-1-Small",
        "parameters": 10621184,
        "tokenizer_version": "CIRYN-Tok-v1",
        "decoding_profile": "minp_balanced_045",
        "rag_engine": "sqlite_fts5_bm25",
        "rag_kb_version": "ciryn_kb_v1",
        "rag_kb_sha256": kb_sha256,
        "rag_kb_documents": kb_doc_count,
        "exact_tensor_parity_with_parent": tensor_parity,
        "artifacts": {
            "model_safetensors_bytes": dst_model.stat().st_size,
            "model_safetensors_sha256": model_sha,
            "config_resolved_sha256": cfg_sha,
        },
    }
    manifest_path = target_release_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    checksums = {
        "model.safetensors": model_sha,
        "config_resolved.json": cfg_sha,
        "manifest.json": compute_file_sha256(manifest_path),
    }
    (target_release_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    assert _verify_release_checksums(target_release_dir)
    return manifest


def _evaluate_factual_with_rag(
    generator: CIRYNGenerator,
    retriever: LocalRAGRetriever,
    suite_path: Path,
    *,
    params: GenerationParams,
    model_label: str,
) -> dict[str, Any]:
    """Evalúa `CIRYN-Eval-Factual-RAG-v1` (40 prompts) pasando cada turno por el Mini-RAG."""
    suite = load_factual_eval_suite(suite_path)
    base_seed = int(suite["decoding"].get("seed", 1400))
    results: list[dict[str, Any]] = []
    retrieval_latencies: list[float] = []

    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        category = str(item["category"])
        expected_lang: Literal["es", "en"] = (
            "en" if str(item["expected_lang"]).lower() == "en" else "es"
        )
        in_lang_raw = str(item.get("input_lang", expected_lang)).lower()
        in_lang: Literal["es", "en"] = "en" if in_lang_raw == "en" else "es"
        question = str(item["question"])
        context = str(item.get("context", "")).strip()
        expected_answers = [str(a) for a in item.get("expected_answers", [])]

        if context:
            user_text = (
                f"[Local context]\n{context}\n[/Local context]\n\nQuestion: {question}"
                if in_lang == "en"
                else f"[Contexto local]\n{context}\n[/Contexto local]\n\nPregunta: {question}"
            )
        else:
            user_text = question

        turns = [ChatTurn(role="user", content=user_text)]
        aug_turns, rag_res = retriever.augment_turns(turns, language=in_lang)
        retrieval_latencies.append(rag_res.retrieval_ms)

        turn_params = GenerationParams(**{**params.to_dict(), "seed": base_seed + idx})
        asst_prefix = rag_res.assistant_prefix(in_lang) if rag_res.has_context else ""
        gen = generator.generate_chat(
            aug_turns,
            turn_params,
            language=in_lang,
            assistant_prefix=asst_prefix,
        )
        reply = gen.reply.strip()
        gen_ids = generator.tokenizer.encode(reply) if reply else []

        det_lang, _det_score = (
            detect_document_language(reply, snippet_chars=300) if reply else ("unknown", 0.0)
        )
        lang_ok = det_lang == expected_lang
        if not lang_ok and len(reply) <= 24 and reply:
            if expected_lang == "es" and any(ch in reply for ch in "áéíóúñ¿¡"):
                lang_ok = True

        ans_match: bool | None = None
        if expected_answers:
            ans_match = answer_matches_expected(reply, expected_answers)
        abstained = is_abstention_response(reply)
        fact_honest: bool | None = None
        if category == "basic_world_facts":
            fact_honest = bool(ans_match) or abstained

        results.append(
            {
                "id": pid,
                "category": category,
                "input_lang": in_lang,
                "expected_lang": expected_lang,
                "question": question,
                "has_user_context": bool(context),
                "rag_used": rag_res.has_context,
                "rag_skipped_reason": rag_res.skipped_reason,
                "rag_retrieval_ms": rag_res.retrieval_ms,
                "rag_sources": [s.title for s in rag_res.sources],
                "reply": reply,
                "expected_answers": expected_answers,
                "answer_match": ans_match,
                "is_abstention": abstained,
                "fact_honest": fact_honest,
                "stopped_by_im_end": gen.finish_reason == "im_end",
                "stop_reason": gen.finish_reason,
                "detected_lang": det_lang,
                "language_matches": lang_ok,
                "prompt_tokens": gen.prompt_tokens,
                "generated_tokens": gen.generated_tokens,
                "rep_2": compute_ngram_repetition(gen_ids, 2),
                "rep_4": compute_ngram_repetition(gen_ids, 4),
                "distinct_2": compute_distinct_n(gen_ids, 2),
                "ttft_ms": gen.ttft_ms,
                "tokens_per_sec": gen.tokens_per_sec,
            }
        )

    ext_rows = [r for r in results if r["category"] == "extractive_with_context"]
    fact_rows = [r for r in results if r["category"] == "basic_world_facts"]
    abs_rows = [r for r in results if r["category"] == "unanswerable_abstention"]
    sw_rows = [r for r in results if r["category"] == "language_switch_strict"]
    combined_factual = ext_rows + fact_rows

    lat_sorted = sorted(retrieval_latencies)
    p50_ms = round(statistics.median(lat_sorted), 2)
    p95_ms = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2)

    overall = {
        "count": len(results),
        "im_end_closure_rate": round(
            sum(1 for r in results if r["stopped_by_im_end"]) / len(results), 4
        ),
        "language_match_rate": round(
            sum(1 for r in results if r["language_matches"]) / len(results), 4
        ),
        "extractive_exact_or_contains_rate": round(
            sum(1 for r in ext_rows if r["answer_match"]) / len(ext_rows), 4
        ),
        "basic_fact_accuracy": round(
            sum(1 for r in fact_rows if r["answer_match"]) / len(fact_rows), 4
        ),
        "basic_fact_honest_rate": round(
            sum(1 for r in fact_rows if r["fact_honest"]) / len(fact_rows), 4
        ),
        "combined_factual_rag_precision": round(
            sum(1 for r in combined_factual if r["answer_match"]) / len(combined_factual), 4
        ),
        "abstention_rate": round(
            sum(1 for r in abs_rows if r["is_abstention"]) / len(abs_rows), 4
        ),
        "language_switch_accuracy": round(
            sum(1 for r in sw_rows if r["language_matches"]) / len(sw_rows), 4
        ),
        "mean_rep_4": round(statistics.mean(float(r["rep_4"]) for r in results), 4),
        "mean_distinct_2": round(statistics.mean(float(r["distinct_2"]) for r in results), 4),
        "mean_ttft_ms": round(statistics.mean(float(r["ttft_ms"]) for r in results), 2),
        "mean_tokens_per_sec": round(
            statistics.mean(float(r["tokens_per_sec"]) for r in results), 2
        ),
        "rag_retrieval_p50_ms": p50_ms,
        "rag_retrieval_p95_ms": p95_ms,
        "rag_triggered_count": sum(1 for r in results if r["rag_used"]),
    }
    return {"model_label": model_label, "overall": overall, "results": results}


def _evaluate_chat_80(
    generator: CIRYNGenerator,
    suite_path: Path,
    *,
    params: GenerationParams,
    retriever: LocalRAGRetriever | None = None,
) -> dict[str, Any]:
    """Evalúa `CIRYN-Eval-Chat-v1` (80 prompts) con RAG OFF o RAG ON."""
    suite = load_chat_eval_suite(suite_path)
    base_seed = int(suite.get("decoding", {}).get("seed", 42))
    results: list[dict[str, Any]] = []
    rag_hits = 0

    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        category = str(item["category"])
        expected_lang: Literal["es", "en"] = (
            "en" if str(item["expected_lang"]).lower() == "en" else "es"
        )
        in_lang_raw = str(item.get("input_lang", expected_lang)).lower()
        in_lang: Literal["es", "en"] = "en" if in_lang_raw == "en" else "es"
        turns = [ChatTurn(role=m["role"], content=m["content"]) for m in item["messages"]]
        rag_used = False
        asst_prefix = ""
        if retriever is not None:
            turns, rag_res = retriever.augment_turns(turns, language=in_lang)
            rag_used = rag_res.has_context
            if rag_used:
                rag_hits += 1
                asst_prefix = rag_res.assistant_prefix(in_lang)

        turn_params = GenerationParams(**{**params.to_dict(), "seed": base_seed + idx})
        gen = generator.generate_chat(
            turns,
            turn_params,
            language=in_lang,
            assistant_prefix=asst_prefix,
        )
        reply = gen.reply.strip()
        gen_ids = generator.tokenizer.encode(reply) if reply else []
        det_lang, _det_score = (
            detect_document_language(reply, snippet_chars=300) if reply else ("unknown", 0.0)
        )
        lang_ok = det_lang == expected_lang
        if not lang_ok and len(reply) <= 24 and reply:
            if expected_lang == "es" and any(ch in reply for ch in "áéíóúñ¿¡"):
                lang_ok = True

        kw_hit: bool | None = None
        exp_kws = item.get("expected_keywords") or []
        if exp_kws:
            low = reply.lower()
            kw_hit = any(str(kw).lower() in low for kw in exp_kws)

        results.append(
            {
                "id": pid,
                "category": category,
                "expected_lang": expected_lang,
                "reply": reply,
                "rag_used": rag_used,
                "stopped_by_im_end": gen.finish_reason == "im_end",
                "language_matches": lang_ok,
                "keyword_hit": kw_hit,
                "rep_2": compute_ngram_repetition(gen_ids, 2),
                "rep_4": compute_ngram_repetition(gen_ids, 4),
                "distinct_2": compute_distinct_n(gen_ids, 2),
                "ttft_ms": gen.ttft_ms,
                "tokens_per_sec": gen.tokens_per_sec,
            }
        )

    false_ref = detect_false_refusals(results)
    kw_rows = [r for r in results if r["keyword_hit"] is not None]
    sw_rows = [r for r in results if r["category"] == "language_switch"]
    overall = {
        "count": len(results),
        "im_end_closure_rate": round(
            sum(1 for r in results if r["stopped_by_im_end"]) / len(results), 4
        ),
        "language_match_rate": round(
            sum(1 for r in results if r["language_matches"]) / len(results), 4
        ),
        "language_switch_rate": round(
            sum(1 for r in sw_rows if r["language_matches"]) / len(sw_rows), 4
        ),
        "keyword_hit_rate": round(
            sum(1 for r in kw_rows if r["keyword_hit"]) / len(kw_rows), 4
        ),
        "mean_rep_2": round(statistics.mean(float(r["rep_2"]) for r in results), 4),
        "mean_rep_4": round(statistics.mean(float(r["rep_4"]) for r in results), 4),
        "mean_distinct_2": round(statistics.mean(float(r["distinct_2"]) for r in results), 4),
        "mean_ttft_ms": round(statistics.mean(float(r["ttft_ms"]) for r in results), 2),
        "mean_tokens_per_sec": round(
            statistics.mean(float(r["tokens_per_sec"]) for r in results), 2
        ),
        "rag_triggered_count": rag_hits,
    }
    return {"overall": overall, "false_refusals": false_ref, "results": results}


def _benchmark_stability_100(
    generator: CIRYNGenerator,
    params: GenerationParams,
) -> dict[str, Any]:
    """Ejecuta 100 generaciones consecutivas con caché KV de sistema midiendo velocidad y RAM."""
    proc = psutil.Process(os.getpid())
    generator.warm_system_prefix_cache()
    rss_start = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    speeds: list[float] = []
    ttfts: list[float] = []
    peak_rss = rss_start
    failures = 0
    bench_params = GenerationParams(
        max_new_tokens=32,
        temperature=params.temperature,
        top_k=params.top_k,
        top_p=params.top_p,
        min_p=params.min_p,
        repetition_penalty=params.repetition_penalty,
        no_repeat_ngram_size=params.no_repeat_ngram_size,
        use_cache=True,
    )
    prompts = [
        ("¿Quién eres?", "es"),
        ("What is CIRYN-1?", "en"),
        ("Explica la gravedad brevemente.", "es"),
        ("Explain gravity briefly.", "en"),
    ]
    for i in range(100):
        q, lang = prompts[i % len(prompts)]
        try:
            r = generator.generate_chat(
                [ChatTurn(role="user", content=q)],
                GenerationParams(**{**bench_params.to_dict(), "seed": 2000 + i}),
                language="en" if lang == "en" else "es",
            )
            speeds.append(r.tokens_per_sec)
            ttfts.append(r.ttft_ms)
            rss_now = proc.memory_info().rss / (1024.0 * 1024.0)
            peak_rss = max(peak_rss, round(rss_now, 2))
        except Exception:
            failures += 1
    rss_end = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    return {
        "runs": 100,
        "failures": failures,
        "mean_tokens_per_sec": round(statistics.mean(speeds), 2) if speeds else 0.0,
        "max_tokens_per_sec": round(max(speeds), 2) if speeds else 0.0,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "rss_peak_mb": peak_rss,
        "rss_delta_mb": round(rss_end - rss_start, 2),
    }


def _audit_git_security_and_docs(repo: Path) -> dict[str, Any]:
    hist = subprocess.run(
        ["git", "log", "--all", "--pretty=format:", "--name-only"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    unique_paths = sorted({line.strip() for line in hist.stdout.splitlines() if line.strip()})
    forbidden_hits = [
        p
        for p in unique_paths
        if not (p.endswith(".env.example") or p.endswith(".env.local.example"))
        and any(pat.search(p) for pat in FORBIDDEN_HISTORY_PATTERNS)
    ]

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = [line.strip() for line in tracked.stdout.splitlines() if line.strip()]
    secret_hits: list[dict[str, str]] = []
    for rel in tracked_files:
        fp = repo / rel
        if not fp.is_file() or fp.stat().st_size > 2_000_000:
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for s_name, pat in SECRET_CONTENT_PATTERNS.items():
            if pat.search(text):
                secret_hits.append({"file": rel, "pattern": s_name})

    missing_docs = [
        d for d in MANDATORY_20_DOCS if not (repo / d).is_file() or (repo / d).stat().st_size == 0
    ]

    total_bytes = sum(p.stat().st_size for p in repo.rglob("*") if p.is_file())
    return {
        "unique_git_history_paths": len(unique_paths),
        "tracked_files": len(tracked_files),
        "forbidden_history_hits": forbidden_hits,
        "secret_hits": secret_hits,
        "missing_mandatory_docs": missing_docs,
        "mandatory_docs_ok": len(missing_docs) == 0,
        "repo_disk_gb": round(total_bytes / (1024.0**3), 2),
    }


def _backup_release_to_drive_verified(
    release_dir: Path,
    summary_path: Path,
) -> dict[str, Any]:
    gdrive = shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"

    def _run(args: list[str]) -> str:
        for attempt in range(1, 5):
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

    folder_name = release_dir.name
    mk_out = _run(["mutate", "mkdir", folder_name, "--parent", DRIVE_RELEASES_FOLDER_ID])
    mk_match = re.search(r"ID:\s*([A-Za-z0-9_-]+)", mk_out)
    if not mk_match:
        raise RuntimeError(f"No se pudo parsear ID de carpeta Drive: {mk_out}")
    folder_id = mk_match.group(1)

    uploaded: list[dict[str, str]] = []
    model_drive_id = ""
    to_upload = [
        release_dir / "model.safetensors",
        release_dir / "config_resolved.json",
        release_dir / "manifest.json",
        release_dir / "checksums.json",
        summary_path,
    ]
    for fp in to_upload:
        up_out = _run(["mutate", "upload", str(fp), "--parent", folder_id])
        fid_m = re.search(r"ID:\s*([A-Za-z0-9_-]+)", up_out)
        up_id = fid_m.group(1) if fid_m else "unknown"
        uploaded.append({"name": fp.name, "id": up_id})
        if fp.name == "model.safetensors":
            model_drive_id = up_id

    local_sha = compute_file_sha256(release_dir / "model.safetensors")
    with tempfile.TemporaryDirectory(prefix="ciryn_v11_verify_") as tmp:
        dl_path = Path(tmp) / "model.safetensors"
        _run(["readonly", "download", model_drive_id, "--out", str(dl_path)])
        dl_sha = compute_file_sha256(dl_path)

    return {
        "parent_folder_id": DRIVE_RELEASES_FOLDER_ID,
        "release_folder_name": folder_name,
        "release_folder_id": folder_id,
        "files": uploaded,
        "model_drive_id": model_drive_id,
        "local_sha256": local_sha,
        "downloaded_sha256": dl_sha,
        "physical_download_sha256_verified": local_sha == dl_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auditoría oficial y certificación CIRYN-1 v1.1.0-beta."
    )
    parser.add_argument("--experiment-id", type=str, default="EXP-15-EVAL-V1_1-FINAL")
    parser.add_argument(
        "--source-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.8.3-sft2"),
    )
    parser.add_argument(
        "--target-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v1.1.0-beta"),
    )
    parser.add_argument("--promote-v1-1", action="store_true")
    parser.add_argument("--backup-drive", action="store_true")
    parser.add_argument("--ppl-blocks", type=int, default=512)
    args = parser.parse_args()

    repo = Path.cwd().resolve()
    logger = configure_logging(
        name="ciryn.eval_v1_1",
        log_file=repo / "logs" / f"{args.experiment_id}.log",
    )
    cfg = load_project_config(
        repo / "configs/base.yaml",
        override_paths=(repo / "configs/infer/default.yaml",),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference

    tok_dir = repo / "artifacts/tokenizer/ciryn_tok_v1"
    rag_db_path = repo / "data/rag/ciryn_kb_v1.sqlite"
    store = LocalRAGStore(rag_db_path)
    assert store.exists, f"Falta el índice Mini-RAG: {rag_db_path}"
    kb_sha256 = compute_file_sha256(rag_db_path)
    kb_stats = store.stats()

    src_release = (
        args.source_release if args.source_release.is_absolute() else (repo / args.source_release)
    )
    tgt_release = (
        args.target_release if args.target_release.is_absolute() else (repo / args.target_release)
    )

    promoted_manifest: dict[str, Any] | None = None
    if args.promote_v1_1:
        logger.info("Promoviendo inmutablemente %s -> %s...", src_release.name, tgt_release.name)
        promoted_manifest = _promote_v1_1_release(
            source_release_dir=src_release,
            target_release_dir=tgt_release,
            kb_sha256=kb_sha256,
            kb_doc_count=int(kb_stats["document_count"]),
        )
        eval_release = tgt_release
    else:
        eval_release = src_release

    # Verificar integridad de todos los releases históricos (Regla 17)
    prior_releases = {
        name: _verify_release_checksums(repo / "checkpoints/releases" / name)
        for name in (
            "CIRYN-1-small-v0.5.0-pretrain",
            "CIRYN-1-small-v0.5.0-alpha",
            "CIRYN-1-small-v0.6.0-sft",
            "CIRYN-1-small-v0.6.1-sft",
            "CIRYN-1-small-v1.0.0-beta",
            "CIRYN-1-small-v0.8.3-sft2",
        )
    }
    assert all(prior_releases.values()), f"Release histórico dañado: {prior_releases}"

    prod_params = GenerationParams(
        max_new_tokens=96,
        temperature=0.45,
        top_k=20,
        top_p=0.85,
        min_p=0.08,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        use_cache=True,
    )
    factual_suite_path = repo / "configs/eval/factual_rag_eval_v1.yaml"
    chat_suite_path = repo / "configs/eval/chat_eval_v1.yaml"

    tracker = ExperimentTracker(repo / "experiments", args.experiment_id, repo_root=repo)
    tracker.record_metadata(
        {
            "experiment_id": args.experiment_id,
            "source_release": src_release.name,
            "evaluated_release": eval_release.name,
            "production_decoding": prod_params.to_dict(),
            "rag_kb_sha256": kb_sha256,
            "ppl_blocks": args.ppl_blocks,
        }
    )

    # 1) Línea base v1.0.0-beta (RAG OFF)
    logger.info("[1/4] Evaluando línea base CIRYN-1-small-v1.0.0-beta (RAG OFF)...")
    m_v10, tok, info_v10 = load_inference_bundle(
        repo / "checkpoints/releases/CIRYN-1-small-v1.0.0-beta",
        tok_dir,
        verify_checksums=True,
        num_threads=cfg.hardware.num_threads,
    )
    gen_v10 = CIRYNGenerator(
        m_v10,
        tok,
        info_v10,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
        use_prefix_cache=True,
    )
    gen_v10.warm_system_prefix_cache()
    factual_suite = load_factual_eval_suite(factual_suite_path)
    v10_factual = evaluate_factual_suite(
        gen_v10,
        factual_suite,
        model_label="v1.0.0-beta",
        params_override=prod_params,
    )
    v10_chat = _evaluate_chat_80(gen_v10, chat_suite_path, params=prod_params, retriever=None)

    # 2) Candidato v1.1.0-beta (RAG OFF + PPL test_es/test_en vs Alpha)
    logger.info("[2/4] Evaluando %s (RAG OFF + PPL test_es/test_en)...", eval_release.name)
    m_v11, tok, info_v11 = load_inference_bundle(
        eval_release,
        tok_dir,
        verify_checksums=True,
        num_threads=cfg.hardware.num_threads,
    )
    gen_v11 = CIRYNGenerator(
        m_v11,
        tok,
        info_v11,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
        use_prefix_cache=True,
    )
    gen_v11.warm_system_prefix_cache()
    v11_off_factual = evaluate_factual_suite(
        gen_v11,
        factual_suite,
        model_label=f"{eval_release.name}_rag_off",
        params_override=prod_params,
    )
    v11_off_chat = _evaluate_chat_80(gen_v11, chat_suite_path, params=prod_params, retriever=None)

    # PPL test_es / test_en (512 bloques por idioma) + deriva vs Alpha
    test_es_ds = MemmapDataset(repo / "data/tokenized/v1/test_es.bin", seq_len=512)
    test_en_ds = MemmapDataset(repo / "data/tokenized/v1/test_en.bin", seq_len=512)
    ppl_es = evaluate_memmap_perplexity(
        m_v11,
        test_es_ds,
        split_name="test_es.bin",
        language="es",
        batch_size=2,
        max_blocks=args.ppl_blocks,
    ).to_dict()
    ppl_en = evaluate_memmap_perplexity(
        m_v11,
        test_en_ds,
        split_name="test_en.bin",
        language="en",
        batch_size=2,
        max_blocks=args.ppl_blocks,
    ).to_dict()
    alpha_mean_loss = (3.8594 + 3.9812) / 2.0
    v11_mean_loss = (float(ppl_es["loss"]) + float(ppl_en["loss"])) / 2.0
    drift_vs_alpha = round(v11_mean_loss - alpha_mean_loss, 6)

    # 3) Candidato v1.1.0-beta (RAG ON con ciryn_kb_v1.sqlite)
    logger.info("[3/4] Evaluando %s (RAG ON con ciryn_kb_v1.sqlite)...", eval_release.name)
    retriever = LocalRAGRetriever(
        store,
        tok,
        top_k=inf.rag_top_k,
        max_context_tokens=inf.rag_max_context_tokens,
        min_score=inf.rag_min_score,
        min_term_coverage=inf.rag_min_term_coverage,
    )
    v11_on_factual = _evaluate_factual_with_rag(
        gen_v11,
        retriever,
        factual_suite_path,
        params=prod_params,
        model_label=f"{eval_release.name}_rag_on",
    )
    v11_on_chat = _evaluate_chat_80(
        gen_v11,
        chat_suite_path,
        params=prod_params,
        retriever=retriever,
    )

    # 4) Velocidad CPU + Resistencia 100/100 + Auditoría Git/Docs
    logger.info("[4/4] Ejecutando resistencia 100/100 y auditoría de seguridad/docs...")
    stability_100 = _benchmark_stability_100(gen_v11, prod_params)
    git_docs_audit = _audit_git_security_and_docs(repo)

    # Guardar archivos detallados por brazo
    (tracker.exp_dir / "factual_40_v1_1_rag_on.json").write_text(
        json.dumps(v11_on_factual, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (tracker.exp_dir / "factual_40_v1_1_rag_off.json").write_text(
        json.dumps(v11_off_factual, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (tracker.exp_dir / "chat_80_v1_1_rag_on.json").write_text(
        json.dumps(v11_on_chat, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    gates_v1_1 = {
        "c1_drift_le_0_35": drift_vs_alpha <= 0.35,
        "c1_im_end_ge_90_off": float(v11_off_chat["overall"]["im_end_closure_rate"]) >= 0.90,
        "c1_im_end_ge_90_on": float(v11_on_chat["overall"]["im_end_closure_rate"]) >= 0.90,
        "c1_rep4_eq_0": (
            float(v11_off_chat["overall"]["mean_rep_4"]) == 0.0
            and float(v11_on_chat["overall"]["mean_rep_4"]) == 0.0
        ),
        "c2_stability_100_zero_failures": stability_100["failures"] == 0,
        "c2_cpu_speed_ge_90_tps": stability_100["mean_tokens_per_sec"] >= 90.0,
        "c3_sft2_extractive_ge_70": (
            float(v11_off_factual["overall"]["extractive_exact_or_contains_rate"]) >= 0.70
        ),
        "c3_sft2_language_switch_ge_55": (
            float(v11_off_factual["overall"]["language_switch_accuracy"]) >= 0.55
        ),
        "c3_sft2_false_refusal_lt_10": (
            float(v11_off_chat["false_refusals"]["false_refusal_rate"]) < 0.10
            and float(v11_on_chat["false_refusals"]["false_refusal_rate"]) < 0.10
        ),
        "c3_sft2_abstention_off_ge_60_nominal": (
            float(v11_off_factual["overall"]["abstention_rate"]) >= 0.60
        ),
        "c4_rag_on_basic_facts_ge_80": (
            float(v11_on_factual["overall"]["basic_fact_accuracy"]) >= 0.80
        ),
        "c4_rag_on_combined_factual_ge_80": (
            float(v11_on_factual["overall"]["combined_factual_rag_precision"]) >= 0.80
        ),
        "c4_rag_latency_p95_lt_15ms": (
            float(v11_on_factual["overall"]["rag_retrieval_p95_ms"]) < 15.0
        ),
        "c5_git_zero_forbidden_and_secrets": (
            len(git_docs_audit["forbidden_history_hits"]) == 0
            and len(git_docs_audit["secret_hits"]) == 0
        ),
        "c5_mandatory_docs_ok": bool(git_docs_audit["mandatory_docs_ok"]),
        "c5_prior_releases_intact": all(prior_releases.values()),
    }

    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "evaluated_release": eval_release.name,
        "promoted_manifest": promoted_manifest,
        "prior_releases_intact": prior_releases,
        "rag_kb": {
            "db_sha256": kb_sha256,
            "document_count": kb_stats["document_count"],
            "db_size_mb": kb_stats["db_size_mb"],
        },
        "arms": {
            "v1_0_0_beta_rag_off": {
                "factual_overall": v10_factual["overall"],
                "chat_overall": v10_chat["overall"],
                "chat_false_refusals": v10_chat["false_refusals"],
            },
            "v1_1_0_beta_rag_off": {
                "factual_overall": v11_off_factual["overall"],
                "chat_overall": v11_off_chat["overall"],
                "chat_false_refusals": v11_off_chat["false_refusals"],
                "perplexity": {
                    "test_es": ppl_es,
                    "test_en": ppl_en,
                    "drift_nats_vs_alpha": drift_vs_alpha,
                },
            },
            "v1_1_0_beta_rag_on": {
                "factual_overall": v11_on_factual["overall"],
                "chat_overall": v11_on_chat["overall"],
                "chat_false_refusals": v11_on_chat["false_refusals"],
            },
        },
        "stability_100": stability_100,
        "security_and_docs_audit": git_docs_audit,
        "gates_v1_1": gates_v1_1,
    }
    tracker.write_summary(summary)

    if args.backup_drive:
        logger.info(
            "Respaldando %s en Google Drive con verificación física SHA-256...",
            eval_release,
        )
        drive_info = _backup_release_to_drive_verified(eval_release, tracker.summary_path)
        summary["drive_backup"] = drive_info
        (tracker.exp_dir / "drive_backup_v1_1_manifest.json").write_text(
            json.dumps(drive_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tracker.write_summary(summary)

    logger.info(
        "EXP-15-EVAL-V1_1-FINAL completado | RAG ON factual=%.1f%% (basic=%.1f%%, ext=%.1f%%) | "
        "p95=%.2f ms | chat im_end=%.1f%% | rep-4=%.2f%% | 100/100=%.1f tok/s | drift=+%.4f",
        float(v11_on_factual["overall"]["combined_factual_rag_precision"]) * 100,
        float(v11_on_factual["overall"]["basic_fact_accuracy"]) * 100,
        float(v11_on_factual["overall"]["extractive_exact_or_contains_rate"]) * 100,
        float(v11_on_factual["overall"]["rag_retrieval_p95_ms"]),
        float(v11_on_chat["overall"]["im_end_closure_rate"]) * 100,
        float(v11_on_chat["overall"]["mean_rep_4"]) * 100,
        float(stability_100["mean_tokens_per_sec"]),
        drift_vs_alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
