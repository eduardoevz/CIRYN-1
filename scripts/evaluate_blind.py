"""Evalúa respuestas multisemilla sobre la suite ciega sellada `CIRYN-Eval-Blind-v1` (Fase 18).

Verifica la huella SHA-256 de la suite privada contra los metadatos de sellado antes de
evaluar y nunca escribe las preguntas por la salida estándar. El informe JSON solo lleva
métricas, ids y la huella; la hoja CSV opcional de rúbrica humana sí contiene preguntas y
respuestas, y es un archivo privado de la persona custodia que no se versiona.

Uso con respuestas ya generadas:
    python scripts/evaluate_blind.py \\
        --seal-metadata <sello.yaml> --suite-path <suite_privada.yaml> \\
        --responses-json <respuestas.json> --output-json <informe.json> \\
        [--mode word_boundary|exact] [--rubric-csv <rubrica.csv>]

`--responses-json` tiene la forma `{"<semilla>": {"<id_pregunta>": "<respuesta>"}}`.

Uso generando con un checkpoint (directorio con `model.safetensors`, `config_resolved.json`
y `checksums.json`); el modelo base continúa el texto de la pregunta, sin plantilla de chat:
    python scripts/evaluate_blind.py \\
        --seal-metadata <sello.yaml> --suite-path <suite_privada.yaml> \\
        --checkpoint <dir_checkpoint> --tokenizer-dir artifacts/tokenizer/ciryn_tok_v1 \\
        --output-json <informe.json> [--seeds 42,43,44] [--save-responses-json <resp.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ciryn.evaluation import (
    evaluate_blind_suite_results,
    load_sealed_blind_suite,
    write_human_rubric_csv,
)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa respuestas multisemilla sobre la suite ciega sellada."
    )
    add = parser.add_argument
    add("--seal-metadata", type=Path, required=True, help="YAML público: sha256 e item_count")
    add("--suite-path", type=Path, required=True, help="Suite ciega privada (YAML o JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--responses-json", type=Path, default=None, help="JSON {semilla: {id: respuesta}}"
    )
    source.add_argument(
        "--checkpoint", type=Path, default=None, help="Directorio del checkpoint a evaluar"
    )
    add("--tokenizer-dir", type=Path, default=None, help="Tokenizador (con --checkpoint)")
    add("--seeds", default="42,43,44", help="Semillas separadas por comas (con --checkpoint)")
    add("--max-new-tokens", type=int, default=128, help="Tokens por respuesta (con --checkpoint)")
    add(
        "--temperature",
        type=float,
        default=None,
        help="Con --checkpoint. Por defecto 0.7 si hay varias semillas y 0.0 con una sola; "
        "0.0 es voraz y todas las semillas dan la misma respuesta",
    )
    add("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Con --checkpoint")
    add(
        "--save-responses-json",
        type=Path,
        default=None,
        help="Guarda las respuestas generadas (archivo privado: no se versiona)",
    )
    add("--output-json", type=Path, required=True, help="Informe JSON de métricas")
    add("--mode", choices=("word_boundary", "exact"), default="word_boundary")
    add("--rubric-csv", type=Path, default=None, help="Hoja CSV privada de rúbrica humana")
    return parser.parse_args(argv)


def _load_responses(path: Path) -> dict[int, dict[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("`--responses-json` debe ser un objeto no vacío {semilla: {id: texto}}")
    responses: dict[int, dict[str, str]] = {}
    for seed_key, replies in raw.items():
        try:
            seed = int(seed_key)
        except ValueError as exc:
            raise ValueError(f"Semilla no entera en `--responses-json`: {seed_key!r}") from exc
        if seed in responses:
            raise ValueError(f"Semilla repetida en `--responses-json`: {seed}")
        if not isinstance(replies, Mapping):
            raise ValueError(f"Las respuestas de la semilla {seed} deben ser {{id: texto}}")
        responses[seed] = {str(k): v for k, v in replies.items()}
    return responses


def _parse_seeds(text: str) -> list[int]:
    try:
        seeds = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"`--seeds` debe ser una lista de enteros: {text!r}") from exc
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("`--seeds` necesita al menos una semilla y sin repetidas")
    return seeds


def _generate_responses(
    suite: Mapping[str, Any], args: argparse.Namespace
) -> dict[int, dict[str, str]]:
    """Genera una respuesta por semilla y pregunta con el checkpoint; no imprime nada."""
    import torch

    from ciryn.evaluation.generation_metrics import generate_text
    from ciryn.inference import load_inference_bundle

    if args.tokenizer_dir is None:
        raise ValueError("`--checkpoint` requiere `--tokenizer-dir`")
    seeds = _parse_seeds(args.seeds)
    temperature = args.temperature
    if temperature is None:
        temperature = 0.7 if len(seeds) > 1 else 0.0
    if temperature < 0.0 or args.max_new_tokens < 1:
        raise ValueError("`--temperature` debe ser >= 0 y `--max-new-tokens` >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("`--device cuda` pedido pero CUDA no está disponible")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = "cpu" if device == "auto" else device

    model, tokenizer, _ = load_inference_bundle(args.checkpoint, args.tokenizer_dir)
    model.to(device)
    closing_ids = {tokenizer.eos_id, tokenizer.im_end_id}

    def answer(prompt: str, seed: int) -> str:
        _, ids = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        # El token de cierre no es parte de la respuesta y haría fallar `--mode exact`.
        # Cualquier otro token especial se conserva: ahí sí es un error del modelo.
        if ids and ids[-1] in closing_ids:
            ids = ids[:-1]
        return tokenizer.decode(ids, skip_special_tokens=False)

    prompts = {str(item["id"]): _item_prompt(item) for item in suite["items"]}
    return {
        seed: {item_id: answer(prompt, seed) for item_id, prompt in prompts.items()}
        for seed in seeds
    }


def _item_prompt(item: Mapping[str, Any]) -> str:
    question = str(item.get("prompt", item.get("question", "")))
    context = item.get("context")
    if isinstance(context, str) and context.strip():
        return f"[Contexto] {context.strip()}\n[Pregunta] {question}"
    return question


def _rubric_rows(
    suite: Mapping[str, Any],
    responses: Mapping[int, Mapping[str, str]],
    item_results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    prompts = {str(item["id"]): _item_prompt(item) for item in suite["items"]}
    return [
        {
            **result,
            "prompt": prompts[str(result["item_id"])],
            "reply": responses[int(result["seed"])][str(result["item_id"])],
        }
        for result in item_results
    ]


def _write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        suite = load_sealed_blind_suite(args.suite_path, seal_metadata_path=args.seal_metadata)
        if args.checkpoint is not None:
            responses = _generate_responses(suite, args)
            if args.save_responses_json is not None:
                _write_json_atomic(
                    {str(seed): replies for seed, replies in responses.items()},
                    args.save_responses_json,
                )
        else:
            responses = _load_responses(args.responses_json)
        results = evaluate_blind_suite_results(suite, responses, mode=args.mode)
    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    report = {
        "suite": str(suite.get("suite", "CIRYN-Eval-Blind-v1")),
        "created_at": datetime.now(UTC).isoformat(),
        "seal_verification": suite["seal_verification"],
        **results,
    }
    _write_json_atomic(report, args.output_json)
    if args.rubric_csv is not None:
        write_human_rubric_csv(
            _rubric_rows(suite, responses, results["item_results"]), args.rubric_csv
        )

    # Solo métricas agregadas por stdout: nunca preguntas ni respuestas.
    pooled = results["pooled"]
    print(
        f"Suite verificada (SHA-256 {suite['seal_verification']['sha256'][:12]}…, "
        f"{results['item_count']} preguntas, semillas {results['seeds']})"
    )
    print(
        f"Exactitud acumulada {pooled['rate']:.4f} "
        f"[IC95 {pooled['ci_low']:.4f}, {pooled['ci_high']:.4f}] · "
        f"media por semilla {results['seed_mean_accuracy']:.4f} "
        f"± {results['seed_std_accuracy']:.4f} · acuerdo {results['agreement_rate']:.4f}"
    )
    print(f"Informe: {args.output_json.name}")
    if args.rubric_csv is not None:
        print(f"Rúbrica humana: {args.rubric_csv.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
