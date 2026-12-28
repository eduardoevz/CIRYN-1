"""Evaluación base de `CIRYN-1-Base-50M` y chequeos del Criterio 4 (Fase 19, `T19.3.1`)."""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from safetensors import safe_open

from ciryn.config import EvalConfig, ModelConfig, load_project_config
from ciryn.evaluation import (
    compute_bilingual_gap,
    evaluate_memmap_perplexity,
    evaluate_prompt_suite,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, MemmapDataset, compute_file_sha256
from ciryn.utils import configure_cpu_threads, set_global_seed

# Protocolo y umbrales congelados en el Criterio 4 del PLAN_FASE_19 (2026-12-28).
V1_SEQ_LEN, V1_BLOCKS, V2_SEQ_LEN = 512, 512, 1024
EXPECTED_TOKENS = 15_023 * 65_536
V1_MAX_PPL = {"es": 35.0, "en": 40.0}
V1_CI_HIGH_BELOW = {"es": 46.00, "en": 52.08}
V2_PPL_BAND = {"es": (19.6, 23.9), "en": (21.2, 25.9)}
MIN_LANGUAGE_MATCHES = 19
MAX_REP_4 = 0.01
MIN_DISTINCT_2 = 0.90


def check_criterion_4(
    *,
    tokens_trained: int,
    v1: dict[str, dict[str, float]],
    v2: dict[str, dict[str, float]],
    language_matches: int,
    empty_responses: int,
    rep_4: float,
    distinct_2: float,
) -> dict[str, bool]:
    """Chequeos automáticos del Criterio 4; la coherencia queda para revisión humana."""
    checks = {"tokens_exactos": tokens_trained == EXPECTED_TOKENS}
    for lang in ("es", "en"):
        low, high = V2_PPL_BAND[lang]
        checks[f"v1_ppl_{lang}"] = v1[lang]["ppl"] <= V1_MAX_PPL[lang]
        checks[f"v1_ic95_{lang}"] = v1[lang]["ppl_ci95_high"] < V1_CI_HIGH_BELOW[lang]
        checks[f"v2_banda_{lang}"] = low <= v2[lang]["ppl"] <= high
    checks["idioma"] = language_matches >= MIN_LANGUAGE_MATCHES
    checks["sin_respuestas_vacias"] = empty_responses == 0
    checks["rep_4"] = rep_4 <= MAX_REP_4
    checks["distinct_2"] = distinct_2 >= MIN_DISTINCT_2
    return checks


def load_verified_model(
    checkpoint_dir: Path, config: ModelConfig
) -> tuple[CIRYNTransformer, str, int, int]:
    """Carga solo `model.safetensors` (CPU FP32) tras verificar su SHA-256.

    Devuelve el modelo, su SHA-256, los tokens entrenados y el paso global.
    """
    checksums = json.loads((checkpoint_dir / "checksums.json").read_text(encoding="utf-8"))
    sha = str(checksums["model.safetensors"])
    path = checkpoint_dir / "model.safetensors"
    model = CIRYNTransformer(config)
    model.load_safetensors(path, device="cpu", expected_sha256=sha)
    model.eval()
    with safe_open(str(path), framework="pt") as fh:
        metadata = fh.metadata()
    return model, sha, int(metadata["tokens_seen"]), int(metadata["global_step"])


def run_evaluation(
    model: CIRYNTransformer,
    tokenizer: CIRYNTokenizer,
    eval_cfg: EvalConfig,
    *,
    tokens_trained: int,
    v1_dir: Path,
    v2_dir: Path,
    batch_size_v1: int,
    batch_size_v2: int,
    seed: int,
) -> dict[str, Any]:
    """Mide perplejidad en `v1` y `v2`, genera las 20 muestras y aplica el Criterio 4."""
    perplexity: dict[str, dict[str, Any]] = {}
    gaps: dict[str, dict[str, float]] = {}
    for name, data_dir, seq_len, max_blocks, batch_size in (
        ("v1", v1_dir, V1_SEQ_LEN, V1_BLOCKS, batch_size_v1),
        ("v2", v2_dir, V2_SEQ_LEN, None, batch_size_v2),
    ):
        results = {}
        perplexity[name] = {}
        for lang in ("es", "en"):
            split = data_dir / f"test_{lang}.bin"
            print(f"Evaluando {name}/{split.name}...", flush=True)
            with MemmapDataset(split, seq_len=seq_len) as dataset:
                results[lang] = evaluate_memmap_perplexity(
                    model,
                    dataset,
                    split_name=split.name,
                    language=lang,
                    batch_size=batch_size,
                    max_blocks=max_blocks,
                )
            perplexity[name][lang] = {
                **results[lang].to_dict(),
                "file_sha256": compute_file_sha256(split),
            }
        gaps[name] = compute_bilingual_gap(results["es"], results["en"])

    print("Generando las muestras de los prompts...", flush=True)
    generation = evaluate_prompt_suite(
        model,
        tokenizer,
        prompts_es=eval_cfg.prompts_es,
        prompts_en=eval_cfg.prompts_en,
        max_new_tokens=eval_cfg.max_new_tokens,
        temperature=eval_cfg.sampling_temperature,
        top_k=eval_cfg.sampling_top_k,
        top_p=eval_cfg.sampling_top_p,
        repetition_penalty=eval_cfg.sampling_repetition_penalty,
        seed=seed,
    )["controlled_sampling"]
    samples = generation["samples"]
    overall = generation["aggregates"]["overall"]
    language_matches = sum(s["language_matches"] for s in samples)
    empty = sum(not re.sub(r"<\|\w+\|>", "", s["continuation"]).strip() for s in samples)

    checks = check_criterion_4(
        tokens_trained=tokens_trained,
        v1=perplexity["v1"],
        v2=perplexity["v2"],
        language_matches=language_matches,
        empty_responses=empty,
        rep_4=overall["mean_rep_4"],
        distinct_2=overall["mean_distinct_2"],
    )
    return {
        "tokens_trained": tokens_trained,
        "perplexity": perplexity,
        "bilingual_gap": gaps,
        "generation": {
            **generation,
            "language_matches": language_matches,
            "empty_responses": empty,
        },
        "criterion_4": {
            "checks": checks,
            "automatic_checks_passed": all(checks.values()),
            "human_coherence_review": "pendiente",
        },
    }


def render_summary(results: dict[str, Any]) -> str:
    """Resumen legible con todas las muestras, sin filtrar, para la revisión humana."""
    lines = [
        f"# {results['experiment_id']}",
        "",
        f"- Commit: `{results['git_commit']}`",
        f"- `model.safetensors` SHA-256: `{results['model_sha256']}`",
        f"- Paso global: `{results['global_step']:,}`",
        f"- Tokens entrenados: `{results['tokens_trained']:,}`",
        "",
        "## Perplejidad",
        "",
        "| Split | Idioma | PPL | IC 95 % | Bloques |",
        "| :-- | :-- | --: | :-- | --: |",
    ]
    for name, by_lang in results["perplexity"].items():
        for lang, r in by_lang.items():
            lines.append(
                f"| {name} | {lang} | {r['ppl']} | "
                f"{r['ppl_ci95_low']}–{r['ppl_ci95_high']} | {r['blocks_evaluated']} |"
            )
    gate = results["criterion_4"]
    lines += ["", "## Criterio 4", ""]
    lines += [f"- {name}: {'PASA' if ok else 'NO PASA'}" for name, ok in gate["checks"].items()]
    gen = results["generation"]
    overall = gen["aggregates"]["overall"]
    lines += [
        "",
        f"- idioma correcto: `{gen['language_matches']}/{len(gen['samples'])}`",
        f"- respuestas vacías: `{gen['empty_responses']}`",
        f"- rep-4 medio: `{overall['mean_rep_4']}`",
        f"- distinct-2 medio: `{overall['mean_distinct_2']}`",
        "",
    ]
    review = gate["human_coherence_review"]
    if isinstance(review, str):  # recién evaluado: aún sin revisor
        lines.append(f"- coherencia (revisión humana): {review.upper()}")
    else:
        lines += [
            f"- coherencia (revisión humana): {review['status'].replace('_', ' ').upper()} "
            f"({review['reviewer']}, {review['date']})",
            f"- notas de la revisión: {review['notes']}",
        ]
    lines += ["", "## Muestras (muestreo controlado)", ""]
    for i, s in enumerate(results["generation"]["samples"], 1):
        lines += [
            f"### {i}. [{s['expected_lang']}] {s['prompt']}",
            "",
            "````text",  # la continuación puede traer ``` propios
            s["continuation"],
            "````",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--v1-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/base_50m.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval/base_eval.yaml"))
    parser.add_argument("--experiment-id", default="EXP-19-EVAL-ALPHA-50M")
    parser.add_argument("--batch-size-v1", type=int, default=4)
    parser.add_argument("--batch-size-v2", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / "configs/base.yaml",
        override_paths=(repo / args.model_config, repo / args.eval_config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.model is not None and cfg.evaluation is not None

    configure_cpu_threads(args.threads)
    set_global_seed(args.seed)
    # Regla 16: con el árbol sucio falla aquí, antes de medir nada.
    tracker = ExperimentTracker(
        cfg.paths.experiments_dir, args.experiment_id, repo_root=repo, allow_dirty=False
    )
    # Sin rutas de `--*-dir`: pueden apuntar a carpetas privadas.
    meta = tracker.record_metadata(
        {
            "model": cfg.model.model_dump(mode="json"),
            "evaluation": cfg.evaluation.model_dump(mode="json"),
            "runtime": {
                "batch_size_v1": args.batch_size_v1,
                "batch_size_v2": args.batch_size_v2,
                "threads": args.threads,
                "seed": args.seed,
            },
        }
    )

    model, model_sha, tokens_trained, global_step = load_verified_model(
        args.checkpoint_dir, cfg.model
    )
    tokenizer = CIRYNTokenizer.from_dir(repo / cfg.evaluation.tokenizer_dir, verify_checksum=True)
    results = {
        "experiment_id": args.experiment_id,
        "git_commit": meta["git_commit"],
        "model_sha256": model_sha,
        "global_step": global_step,
        **run_evaluation(
            model,
            tokenizer,
            cfg.evaluation,
            tokens_trained=tokens_trained,
            v1_dir=args.v1_dir,
            v2_dir=args.v2_dir,
            batch_size_v1=args.batch_size_v1,
            batch_size_v2=args.batch_size_v2,
            seed=args.seed,
        ),
    }
    results["completed_at_utc"] = datetime.now(UTC).isoformat()

    (tracker.exp_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    (tracker.exp_dir / "summary.md").write_text(
        render_summary(results), encoding="utf-8", newline="\n"
    )
    print(json.dumps(results["criterion_4"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
