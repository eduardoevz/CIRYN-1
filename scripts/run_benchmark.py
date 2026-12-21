"""Benchmark de CIRYN: mide cualquier checkpoint con las mismas pruebas y compara dos modelos.

Tiene dos ejes independientes: rendimiento (`system`) y calidad (`quality`).

Uso:
    # Contar los casos y ver cuántos faltan para las metas
    uv run python scripts/run_benchmark.py cases [--extra <casos_nuevos.yaml>]

    # Medir un modelo
    uv run python scripts/run_benchmark.py run --model <carpeta del checkpoint> \\
        --experiment-id <EXP-ID> [--axis both|system|quality] [--kind chat|base] \\
        [--device cpu|cuda] [--text-dir <carpeta con test_es y test_en>]

    # Comparar dos resultados
    uv run python scripts/run_benchmark.py compare <benchmark.json> <benchmark.json>

Con `--blind-suite` usa la suite ciega sellada en lugar de los casos públicos. Las respuestas se
guardan solo en `--private-dir`, que tiene que estar fuera del repositorio.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ciryn.benchmark import (
    RESULT_FORMAT,
    BenchCase,
    BenchmarkConfig,
    CirynAdapter,
    benchmark_fingerprint,
    compare,
    comparison_markdown,
    count_against_goals,
    evaluate_text_set,
    load_benchmark_config,
    load_suites,
    load_text_set,
    measure_system,
    parse_suite,
    result_markdown,
    run_cases,
    summarize,
)
from ciryn.evaluation import load_sealed_blind_suite, write_human_rubric_csv
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training.tracker import ExperimentTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path("configs/eval/benchmark_v1.yaml")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark de CIRYN.")
    sub = parser.add_subparsers(dest="command", required=True)

    cases = sub.add_parser("cases", help="Cuenta los casos y los compara con las metas")
    cases.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cases.add_argument("--extra", type=Path, help="Archivo de casos nuevos para comprobar")

    run = sub.add_parser("run", help="Mide un modelo")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--model", type=Path, required=True, help="Carpeta del checkpoint")
    run.add_argument("--experiment-id", required=True)
    run.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    run.add_argument(
        "--tokenizer-dir", type=Path, default=Path("artifacts/tokenizer/ciryn_tok_v1")
    )
    run.add_argument(
        "--kind",
        choices=("chat", "base"),
        default="chat",
        help="`base` para un modelo solo preentrenado, que no conversa",
    )
    run.add_argument(
        "--axis",
        choices=("both", "system", "quality"),
        default="both",
        help="`system` mide solo velocidad y memoria; `quality`, solo la calidad",
    )
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--limit", type=int, help="Corrida parcial con N casos, solo para probar")
    run.add_argument(
        "--text-dir",
        type=Path,
        help="Carpeta con test_es y test_en (.bin o .jsonl) para medir bits por byte",
    )
    run.add_argument("--review", type=int, default=40, help="Filas de la planilla de revisión")
    run.add_argument("--blind-suite", type=Path, help="Suite ciega privada")
    run.add_argument("--seal-metadata", type=Path, help="YAML público con la huella de la suite")
    run.add_argument("--private-dir", type=Path, help="Carpeta privada para las respuestas ciegas")

    comp = sub.add_parser("compare", help="Compara dos resultados")
    comp.add_argument("baseline", type=Path)
    comp.add_argument("candidate", type=Path)
    comp.add_argument("--output", type=Path, help="Guarda la comparación (.json y .md)")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _cmd_cases(args: argparse.Namespace) -> int:
    config = load_benchmark_config(_resolve(args.config))
    cases, _ = load_suites(config, REPO_ROOT)
    if args.extra is not None:
        raw = yaml.safe_load(_resolve(args.extra).read_text(encoding="utf-8"))
        extra = parse_suite(raw, name=args.extra.stem, checks=config.checks)
        repeated = {c.case_id for c in cases} & {c.case_id for c in extra}
        if repeated:
            raise ValueError(f"Casos con `id` ya usado: {', '.join(sorted(repeated)[:5])}")
        cases += extra
    counts = count_against_goals(cases, config.goals)
    print(f"Casos: {counts['chat_cases']} (y {counts['completion_cases']} frases para continuar)")
    for section in ("languages", "groups"):
        for name, row in counts[section].items():
            state = "cumple" if row["missing"] == 0 else f"faltan {row['missing']}"
            print(f"  {name:<14} {row['have']:>4} de {row['minimum']}: {state}")
    print("Sin regla automática (revisión humana):")
    for name, amount in counts["without_rule"].items():
        print(f"  {name:<24} {amount}")
    return 0


@dataclass(frozen=True)
class _CaseSet:
    cases: list[BenchCase]
    fingerprint: str
    version: str
    seal: Mapping[str, Any] | None


def _private_dir(args: argparse.Namespace) -> Path | None:
    """Valida las opciones de la suite ciega y devuelve su carpeta privada."""
    given = [args.blind_suite, args.seal_metadata, args.private_dir]
    if not any(given):
        return None
    if not all(given):
        raise ValueError("`--blind-suite`, `--seal-metadata` y `--private-dir` van juntos")
    private_dir: Path = args.private_dir.resolve()
    for path in (private_dir, args.blind_suite.resolve()):
        if path.is_relative_to(REPO_ROOT):
            raise ValueError("La suite ciega y sus respuestas tienen que estar fuera del repo")
    return private_dir


def _load_case_set(args: argparse.Namespace, config: BenchmarkConfig) -> _CaseSet:
    if args.blind_suite is None:
        cases, hashes = load_suites(config, REPO_ROOT)
        return _CaseSet(cases, benchmark_fingerprint(config, hashes), config.version, None)
    suite = load_sealed_blind_suite(
        args.blind_suite, seal_metadata_path=_resolve(args.seal_metadata)
    )
    seal = suite["seal_verification"]
    cases = parse_suite(suite, name="blind", checks=config.checks)
    fingerprint = benchmark_fingerprint(config, {"blind": seal["sha256"]})
    return _CaseSet(cases, fingerprint, f"{config.version}-blind", seal)


def _measure_texts(
    adapter: CirynAdapter, config: BenchmarkConfig, text_dir: Path, tokenizer_dir: Path
) -> dict[str, Any]:
    tokenizer = CIRYNTokenizer.from_dir(tokenizer_dir)
    results: dict[str, Any] = {}
    for name in ("test_es", "test_en"):
        binary = text_dir / f"{name}.bin"
        path = binary if binary.exists() else text_dir / f"{name}.jsonl"
        texts = load_text_set(path, tokenizer, max_documents=config.text_documents)
        results[name] = evaluate_text_set(adapter, texts)
        if path == binary:
            # Para comparar con los valores publicados de CIRYN-1, que usan este método.
            results[name]["ppl_blocks_512"] = adapter.block_perplexity(binary)
    return results


def _pick_evenly(items: Sequence[Any], amount: int) -> list[Any]:
    """Elige `amount` elementos repartidos por toda la lista."""
    if amount >= len(items):
        return list(items)
    return [items[idx * len(items) // amount] for idx in range(amount)]


def _write_review_sheet(
    path: Path, rows: Sequence[Mapping[str, Any]], cases: Sequence[BenchCase], amount: int
) -> None:
    """Planilla de revisión humana con una respuesta por caso, de todas las categorías."""
    questions = {c.case_id: "\n".join(f"[{r}] {t}" for r, t in c.messages) for c in cases}
    first_seed = [row for row in rows if row["type"] == "reply" and row["kind"] == "chat"]
    unique = {row["case_id"]: row for row in reversed(first_seed)}
    ordered = sorted(unique.values(), key=lambda r: (r["category"], r["language"], r["case_id"]))
    write_human_rubric_csv(
        [
            {
                "item_id": row["case_id"],
                "category": row["category"],
                "language": row["language"],
                "seed": row["seed"],
                "prompt": questions[row["case_id"]],
                "reply": row["reply"],
                "auto_match": "" if row["correct"] is None else row["correct"],
            }
            for row in _pick_evenly(ordered, amount)
        ],
        path,
    )


def _write_replies(
    args: argparse.Namespace,
    exp_dir: Path,
    private_dir: Path | None,
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[BenchCase],
) -> None:
    """Guarda las respuestas. Las de la suite ciega nunca se escriben dentro del repositorio."""
    review = args.review > 0 and args.kind == "chat"
    if private_dir is None:
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        _write_text(exp_dir / "replies.jsonl", "\n".join(lines) + "\n")
        if review:
            _write_review_sheet(exp_dir / "review.csv", rows, cases, args.review)
        return
    by_seed: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["type"] == "reply":
            by_seed.setdefault(str(row["seed"]), {})[row["case_id"]] = row["reply"]
    # Es el formato que lee scripts/evaluate_blind.py con --responses-json.
    _write_json(private_dir / f"{args.experiment_id}_responses.json", by_seed)
    if review:
        sheet = private_dir / f"{args.experiment_id}_review.csv"
        _write_review_sheet(sheet, rows, cases, args.review)


def _cmd_run(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise ValueError("`--limit` debe ser >= 1")
    private_dir = _private_dir(args)
    config = load_benchmark_config(_resolve(args.config))
    case_set = _load_case_set(args, config)
    cases = case_set.cases if args.limit is None else _pick_evenly(case_set.cases, args.limit)

    model_dir = _resolve(args.model)
    tracker = ExperimentTracker(
        _resolve(args.experiments_dir), args.experiment_id, repo_root=REPO_ROOT
    )
    result_path = tracker.exp_dir / "benchmark.json"
    if result_path.exists():
        raise ValueError(f"{args.experiment_id} ya tiene un resultado: usa otro identificador")

    adapter = CirynAdapter(
        model_dir, _resolve(args.tokenizer_dir), config, device=args.device, threads=args.threads
    )
    metadata = tracker.record_metadata(
        {
            "benchmark": config.model_dump(mode="json"),
            "run": {
                "model": model_dir.name,
                "kind": args.kind,
                "axis": args.axis,
                "limit": args.limit,
            },
        }
    )

    # El rendimiento va primero, para que la calidad no caliente el equipo ni ocupe memoria.
    system = None
    if args.axis != "quality":
        print("Midiendo el rendimiento", flush=True)
        system = measure_system(adapter, config.system)
    if args.axis == "system":
        cases = []

    rows: list[dict[str, Any]] = []
    done: set[str] = set()
    for row in run_cases(adapter, config, cases, model_kind=args.kind):
        rows.append(row)
        if row["case_id"] not in done:
            done.add(row["case_id"])
            if len(done) % 20 == 0:
                print(f"{len(done)} de {len(cases)} casos", flush=True)

    likelihood: dict[str, Any] | None = None
    if args.text_dir is not None and args.axis != "system":
        print("Midiendo bits por byte", flush=True)
        likelihood = _measure_texts(
            adapter, config, _resolve(args.text_dir), _resolve(args.tokenizer_dir)
        )

    result: dict[str, Any] = {
        "format": RESULT_FORMAT,
        "version": case_set.version,
        "fingerprint": case_set.fingerprint,
        "created_at": datetime.now(UTC).isoformat(),
        "experiment_id": args.experiment_id,
        "git_commit": metadata["git_commit"],
        "git_dirty": metadata["git_dirty"],
        "partial": args.limit is not None,
        "seeds": list(config.seeds),
        "model_kind": args.kind,
        "model": adapter.describe(),
        **summarize(rows),
        "likelihood": likelihood,
        "system": system,
    }
    if case_set.seal is not None:
        result["seal_verification"] = case_set.seal

    if rows:
        _write_replies(args, tracker.exp_dir, private_dir, rows, cases)
    _write_text(tracker.exp_dir / "summary.md", result_markdown(result))
    _write_json(result_path, result)

    section = result["accuracy"] or result["choice"]
    if system is not None:
        speeds = [r["tokens_per_sec"]["p50"] for r in system["runs"] if "skipped" not in r]
        print(f"Velocidad: {', '.join(f'{s:.1f}' for s in speeds)} tok/s")
    if likelihood is not None:
        for name, row in likelihood.items():
            print(f"{name}: {row['bits_per_byte']:.4f} bits por byte")
    if section is not None:
        total = section["overall"]
        print(
            f"Aciertos: {100 * total['rate']:.1f} % en {total['cases']} casos "
            f"(margen {100 * total['ci_low']:.1f} a {100 * total['ci_high']:.1f} %)"
        )
    print(f"Informe: {args.experiment_id}/summary.md")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline, candidate = (
        json.loads(_resolve(path).read_text(encoding="utf-8"))
        for path in (args.baseline, args.candidate)
    )
    result = compare(baseline, candidate)
    text = comparison_markdown(result)
    if args.output is not None:
        output = _resolve(args.output)
        _write_json(output.with_suffix(".json"), result)
        _write_text(output.with_suffix(".md"), text)
    print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parse_args(argv)
    commands = {"cases": _cmd_cases, "run": _cmd_run, "compare": _cmd_compare}
    try:
        return commands[args.command](args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
