"""Evaluación comparativa `v1.0.0-beta` vs `v0.8.0-sft2` y respaldo Drive (Fase 14)."""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ciryn.config import load_project_config
from ciryn.data.language import detect_document_language
from ciryn.evaluation import (
    compute_bilingual_gap,
    compute_distinct_n,
    compute_ngram_repetition,
    detect_false_refusals,
    evaluate_factual_suite,
    evaluate_memmap_perplexity,
    load_chat_eval_suite,
    load_factual_eval_suite,
    normalize_eval_text,
)
from ciryn.inference import ChatTurn, CIRYNGenerator, GenerationParams, load_inference_bundle
from ciryn.training import ExperimentTracker, MemmapDataset, compute_file_sha256
from ciryn.utils import (
    collect_hardware_snapshot,
    configure_cpu_threads,
    configure_logging,
    set_global_seed,
)

DRIVE_SFT_PARENT_ID = "1ggLggbP7z417VVZGsW--s4kZ1HMV2p47"


def _evaluate_chat_production(
    generator: CIRYNGenerator,
    suite: dict[str, Any],
    *,
    params_base: GenerationParams,
) -> dict[str, Any]:
    """Evalúa `CIRYN-Eval-Chat-v1` (80 prompts) con el motor calibrado de Fase 12."""
    sys_es = str(suite["system_prompt_es"])
    sys_en = str(suite["system_prompt_en"])
    base_seed = int(suite["decoding"].get("seed", 42))

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["prompts"]):
        pid = str(item["id"])
        category = str(item["category"])
        expected_lang: Literal["es", "en"] = (
            "en" if str(item["expected_lang"]).lower() == "en" else "es"
        )
        if category == "language_switch":
            sess_lang: Literal["es", "en"] = "es" if "es_to_en" in pid else "en"
        else:
            sess_lang = expected_lang
        sys_prompt = sys_es if sess_lang == "es" else sys_en
        turns = [ChatTurn(role="system", content=sys_prompt)]
        for msg in item["messages"]:
            turns.append(ChatTurn(role=msg["role"], content=str(msg["content"])))

        params = GenerationParams(
            max_new_tokens=params_base.max_new_tokens,
            temperature=params_base.temperature,
            top_k=params_base.top_k,
            top_p=params_base.top_p,
            min_p=params_base.min_p,
            repetition_penalty=params_base.repetition_penalty,
            no_repeat_ngram_size=params_base.no_repeat_ngram_size,
            seed=base_seed + idx,
        )
        res = generator.generate_chat(turns, params, language=sess_lang)
        reply = res.reply.strip()
        toks = generator.tokenizer.encode(reply) if reply else []
        det_lang, det_score = (
            detect_document_language(reply, snippet_chars=300) if reply else ("unknown", 0.0)
        )
        norm_reply = normalize_eval_text(reply)
        lang_ok = det_lang == expected_lang
        if not lang_ok and len(reply) < 20 and reply:
            if expected_lang == "es" and norm_reply.rstrip(".") in {
                "positivo",
                "negativo",
                "neutral",
            }:
                lang_ok = True
            elif expected_lang == "en" and norm_reply.rstrip(".") in {
                "positive",
                "negative",
                "neutral",
            }:
                lang_ok = True

        expected_kws = [str(k) for k in item.get("expected_keywords", [])]
        has_kw = len(expected_kws) > 0
        kw_hit = (
            any(normalize_eval_text(kw) in norm_reply for kw in expected_kws) if has_kw else None
        )

        rows.append(
            {
                "id": pid,
                "category": category,
                "expected_lang": expected_lang,
                "reply": reply,
                "stopped_by_im_end": res.finish_reason == "im_end",
                "stop_reason": res.finish_reason,
                "language_matches": lang_ok,
                "detected_lang": det_lang,
                "detected_lang_score": round(det_score, 4),
                "has_keyword_check": has_kw,
                "keyword_hit": kw_hit,
                "generated_tokens": res.generated_tokens,
                "rep_2": round(compute_ngram_repetition(toks, 2), 4),
                "rep_4": round(compute_ngram_repetition(toks, 4), 4),
                "distinct_2": round(compute_distinct_n(toks, 2), 4),
                "ttft_ms": round(res.ttft_ms, 2),
                "tokens_per_sec": round(res.tokens_per_sec, 2),
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = float(len(subset))
        kw_sub = [r for r in subset if r["has_keyword_check"]]
        return {
            "count": len(subset),
            "im_end_closure_rate": round(sum(1 for r in subset if r["stopped_by_im_end"]) / n, 4),
            "language_match_rate": round(sum(1 for r in subset if r["language_matches"]) / n, 4),
            "keyword_hit_rate": (
                round(sum(1 for r in kw_sub if r["keyword_hit"]) / float(len(kw_sub)), 4)
                if kw_sub
                else None
            ),
            "mean_rep_2": round(sum(float(r["rep_2"]) for r in subset) / n, 4),
            "mean_rep_4": round(sum(float(r["rep_4"]) for r in subset) / n, 4),
            "mean_distinct_2": round(sum(float(r["distinct_2"]) for r in subset) / n, 4),
            "mean_ttft_ms": round(sum(float(r["ttft_ms"]) for r in subset) / n, 2),
            "mean_tokens_per_sec": round(sum(float(r["tokens_per_sec"]) for r in subset) / n, 2),
        }

    cats = sorted({r["category"] for r in rows})
    return {
        "overall": _agg(rows),
        "by_category": {c: _agg([r for r in rows if r["category"] == c]) for c in cats},
        "false_refusals": detect_false_refusals(rows),
        "results": rows,
    }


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
        raise RuntimeError(f"gdrive falló: {err}")
    raise RuntimeError("gdrive agotó reintentos por rate limit.")


def _backup_sft2_to_drive(
    release_dir: Path,
    eval_summary_path: Path,
    *,
    folder_name: str,
    parent_id: str,
) -> dict[str, Any]:
    out = _run_gdrive(["mutate", "mkdir", folder_name, "--parent", parent_id])
    match = re.search(r"ID:\s*([A-Za-z0-9_-]+)", out)
    if not match:
        raise RuntimeError(f"No se pudo parsear ID de carpeta Drive: {out}")
    folder_id = match.group(1)

    uploaded: list[dict[str, str]] = []
    model_drive_id = ""
    for fpath in (
        release_dir / "model.safetensors",
        release_dir / "config_resolved.json",
        release_dir / "manifest.json",
        release_dir / "checksums.json",
        eval_summary_path,
    ):
        up_out = _run_gdrive(["mutate", "upload", str(fpath), "--parent", folder_id])
        fid_m = re.search(r"ID:\s*([A-Za-z0-9_-]+)", up_out)
        fid = fid_m.group(1) if fid_m else "unknown"
        uploaded.append({"name": fpath.name, "id": fid})
        if fpath.name == "model.safetensors":
            model_drive_id = fid

    local_sha = compute_file_sha256(release_dir / "model.safetensors")
    with tempfile.TemporaryDirectory() as tmpd:
        dl_path = Path(tmpd) / "model.safetensors"
        _run_gdrive(["readonly", "download", model_drive_id, "--out", str(dl_path)])
        dl_sha = compute_file_sha256(dl_path)

    return {
        "parent_folder_id": parent_id,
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
        description="Evaluación comparativa v1.0.0-beta vs v0.8.0-sft2 (Fase 14)."
    )
    parser.add_argument("--experiment-id", type=str, default="EXP-14-EVAL-SFT2-001")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval/base_eval.yaml"))
    parser.add_argument("--infer-config", type=Path, default=Path("configs/infer/default.yaml"))
    parser.add_argument("--chat-eval", type=Path, default=Path("configs/eval/chat_eval_v1.yaml"))
    parser.add_argument(
        "--factual-eval", type=Path, default=Path("configs/eval/factual_rag_eval_v1.yaml")
    )
    parser.add_argument(
        "--baseline-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v1.0.0-beta"),
    )
    parser.add_argument(
        "--candidate-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.8.0-sft2"),
    )
    parser.add_argument(
        "--alpha-release",
        type=Path,
        default=Path("checkpoints/releases/CIRYN-1-small-v0.5.0-alpha"),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backup-drive", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(
            repo / args.model_config,
            repo / args.eval_config,
            repo / args.infer_config,
        ),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None and cfg.evaluation is not None and cfg.inference is not None
    eval_cfg = cfg.evaluation
    inf_cfg = cfg.inference

    configure_cpu_threads(args.threads)
    set_global_seed(args.seed)
    logger = configure_logging(
        name="ciryn.evaluate_factual",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )

    chat_suite = load_chat_eval_suite((repo / args.chat_eval).resolve())
    factual_suite = load_factual_eval_suite((repo / args.factual_eval).resolve())
    tokenized_dir = (repo / eval_cfg.tokenized_dir).resolve()
    tokenizer_dir = (repo / eval_cfg.tokenizer_dir).resolve()

    # Parámetros calibrados de producción (Fase 12)
    prod_params = GenerationParams(
        max_new_tokens=96,
        temperature=inf_cfg.temperature,
        top_k=inf_cfg.top_k,
        top_p=inf_cfg.top_p,
        min_p=inf_cfg.min_p,
        repetition_penalty=inf_cfg.repetition_penalty,
        no_repeat_ngram_size=inf_cfg.no_repeat_ngram_size,
        seed=args.seed,
    )

    alpha_dir = (repo / args.alpha_release).resolve()
    alpha_sha = compute_file_sha256(alpha_dir / "model.safetensors")
    beta_dir = (repo / args.baseline_release).resolve()
    beta_sha = compute_file_sha256(beta_dir / "model.safetensors")
    cand_dir = (repo / args.candidate_release).resolve()

    # Referencia PPL de v0.5.0-alpha (verificada en EXP-07 y EXP-13)
    alpha_mean_loss_ref = 3.920273

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))

    results: dict[str, Any] = {}
    with ExitStack() as stack:
        test_es_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_es.bin", seq_len=eval_cfg.seq_len)
        )
        test_en_ds = stack.enter_context(
            MemmapDataset(tokenized_dir / "test_en.bin", seq_len=eval_cfg.seq_len)
        )

        for label, rdir in (
            ("v1.0.0-beta", beta_dir),
            (cand_dir.name, cand_dir),
        ):
            logger.info(
                "Evaluando %s con motor producción Fase 12 (min_p=%.2f, T=%.2f)...",
                label,
                prod_params.min_p,
                prod_params.temperature,
            )
            model, tok, info = load_inference_bundle(
                rdir,
                tokenizer_dir,
                model_cfg=cfg.model,
                verify_checksums=True,
                num_threads=args.threads,
            )
            gen = CIRYNGenerator(
                model,
                tok,
                info,
                system_prompt_es=inf_cfg.system_prompt_es,
                system_prompt_en=inf_cfg.system_prompt_en,
                use_prefix_cache=True,
            )
            gen.warm_system_prefix_cache()

            factual_res = evaluate_factual_suite(
                gen, factual_suite, model_label=label, params_override=prod_params
            )
            chat_res = _evaluate_chat_production(gen, chat_suite, params_base=prod_params)

            es_ppl = evaluate_memmap_perplexity(
                model,
                test_es_ds,
                split_name="test_es.bin",
                language="es",
                batch_size=eval_cfg.batch_size,
                max_blocks=eval_cfg.eval_blocks_per_lang,
            )
            en_ppl = evaluate_memmap_perplexity(
                model,
                test_en_ds,
                split_name="test_en.bin",
                language="en",
                batch_size=eval_cfg.batch_size,
                max_blocks=eval_cfg.eval_blocks_per_lang,
            )
            gap = compute_bilingual_gap(es_ppl, en_ppl)
            drift_vs_alpha = round(float(gap["mean_loss"]) - alpha_mean_loss_ref, 6)

            (tracker.exp_dir / f"factual_40_{label}.json").write_text(
                json.dumps(factual_res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (tracker.exp_dir / f"chat_80_{label}.json").write_text(
                json.dumps(chat_res, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            results[label] = {
                "model_sha256": info.model_sha256,
                "factual_rag_v1": {
                    "overall": factual_res["overall"],
                    "by_category": factual_res["by_category"],
                    "by_language": factual_res["by_language"],
                },
                "chat_eval_v1": {
                    "overall": chat_res["overall"],
                    "by_category": chat_res["by_category"],
                    "false_refusals": chat_res["false_refusals"],
                },
                "perplexity": {
                    "test_es": es_ppl.to_dict(),
                    "test_en": en_ppl.to_dict(),
                    "bilingual_gap": gap,
                    "drift_nats_vs_alpha": drift_vs_alpha,
                },
            }
            logger.info(
                "-> %s | ext=%.1f%% | abs=%.1f%% | fact=%.1f%% | sw=%.1f%% | "
                "chat_im_end=%.1f%% | false_ref=%.1f%% | rep4=%.2f%% | drift=%+.4f",
                label,
                100.0 * float(factual_res["overall"]["extractive_exact_or_contains_rate"] or 0.0),
                100.0 * float(factual_res["overall"]["abstention_rate"] or 0.0),
                100.0 * float(factual_res["overall"]["basic_fact_accuracy"] or 0.0),
                100.0 * float(factual_res["overall"]["language_switch_accuracy"] or 0.0),
                100.0 * float(chat_res["overall"]["im_end_closure_rate"]),
                100.0 * float(chat_res["false_refusals"]["false_refusal_rate"]),
                100.0 * float(chat_res["overall"]["mean_rep_4"]),
                drift_vs_alpha,
            )
            del gen, model
            gc.collect()

    cand = results[cand_dir.name]
    f_ov = cand["factual_rag_v1"]["overall"]
    c_ov = cand["chat_eval_v1"]["overall"]
    fr_rate = float(cand["chat_eval_v1"]["false_refusals"]["false_refusal_rate"])
    drift_val = float(cand["perplexity"]["drift_nats_vs_alpha"])

    gates = {
        "im_end_ge_90": float(c_ov["im_end_closure_rate"]) >= 0.90,
        "rep4_eq_0": float(c_ov["mean_rep_4"]) == 0.0,
        "drift_le_0_35": drift_val <= 0.35,
        "false_refusal_lt_10": fr_rate < 0.10,
        "extractive_ge_70": float(f_ov["extractive_exact_or_contains_rate"] or 0.0) >= 0.70,
        "abstention_ge_60": float(f_ov["abstention_rate"] or 0.0) >= 0.60,
        "language_switch_ge_55": float(f_ov["language_switch_accuracy"] or 0.0) >= 0.55,
    }
    passed_all = all(gates.values())

    summary: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "production_decoding": {
            "temperature": prod_params.temperature,
            "top_k": prod_params.top_k,
            "top_p": prod_params.top_p,
            "min_p": prod_params.min_p,
            "repetition_penalty": prod_params.repetition_penalty,
            "no_repeat_ngram_size": prod_params.no_repeat_ngram_size,
        },
        "integrity": {
            "alpha_intact_verified": compute_file_sha256(alpha_dir / "model.safetensors")
            == alpha_sha,
            "beta_intact_verified": compute_file_sha256(beta_dir / "model.safetensors") == beta_sha,
        },
        "comparison": results,
        "phase14_gates": gates,
        "verdict": "PHASE14_APPROVED" if passed_all else "NEEDS_CONTINGENCY_002",
        "hardware_snapshot": collect_hardware_snapshot().to_dict(),
    }
    tracker.write_summary(summary)

    if args.backup_drive:
        logger.info(
            "Respaldando %s en Google Drive con verificación física SHA-256...", cand_dir.name
        )
        drive_info = _backup_sft2_to_drive(
            cand_dir,
            tracker.exp_dir / "summary.json",
            folder_name=cand_dir.name,
            parent_id=DRIVE_SFT_PARENT_ID,
        )
        summary["drive_backup"] = drive_info
        tracker.write_summary(summary)
        (tracker.exp_dir / "drive_backup_sft2_manifest.json").write_text(
            json.dumps(drive_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
