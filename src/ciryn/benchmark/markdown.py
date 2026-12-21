"""Informes legibles de una corrida y de una comparación."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ciryn.benchmark.system import BUSY_CPU_PCT

_QUALITY_LABELS = {
    "language_rate": "Idioma correcto",
    "finished_rate": "Respuestas terminadas",
    "empty_rate": "Respuestas vacías",
    "loop_rate": "Con bucles",
    "rep_2": "Repetición de 2 palabras",
    "rep_4": "Repetición de 4 palabras",
    "distinct_2": "Diversidad de 2 palabras",
}
_VERDICTS = {
    "better": "Mejora",
    "worse": "Empeora",
    "no_clear_difference": "Sin diferencia clara",
}
_SCORE_SECTIONS = (("accuracy", "Aciertos"), ("choice", "Elección entre opciones"))
_DECIDED_ON = {
    "accuracy": "los aciertos",
    "choice": "la elección entre opciones",
    "bits_per_byte": "los bits por byte",
}


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100.0 * value:.1f} %"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " :--- |" * len(header)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _system_lines(result: Mapping[str, Any]) -> list[str]:
    system = result.get("system")
    if system is None:
        return []
    hardware, settings, memory = system["hardware"], system["settings"], system["memory"]
    lines = [
        "## Eje A. Rendimiento",
        "",
        f"Equipo: {hardware['device']} ({hardware['device_type']}, {hardware['threads']} hilos), "
        f"PyTorch {hardware['torch']}. {settings['trials']} repeticiones de "
        f"{settings['new_tokens']} tokens, después de {settings['warmup_runs']} vueltas de "
        "calentamiento.",
        "",
    ]
    if system["cpu_load_before_pct"] > BUSY_CPU_PCT:
        lines += [
            f"**Aviso:** el procesador ya estaba al {system['cpu_load_before_pct']:.0f} % antes de "
            "medir. Cerrá los demás programas y repetí la medición.",
            "",
        ]
    rows: list[tuple[str, ...]] = []
    for run in system["runs"]:
        name = f"{run['prompt_tokens']} tokens"
        if "skipped" in run:
            rows.append((name, run["skipped"], "—", "—"))
            continue
        cells = [f"{run[k]['p50']:.1f} / {run[k]['p95']:.1f}" for k in ("ttft_ms", "tpot_ms")]
        rows.append((name, *cells, f"{run['tokens_per_sec']['p50']:.1f}"))
    lines += _table(
        ("Entrada", "Primer token, ms (p50 / p95)", "Por token, ms (p50 / p95)", "Tokens/s (p50)"),
        rows,
    )
    lines.append(f"- **RAM máxima del proceso:** {memory['ram_peak_mb']} MB")
    if memory["vram_allocated_mb"] is not None:
        lines.append(
            f"- **VRAM máxima:** {memory['vram_allocated_mb']} MB usados por el modelo y "
            f"{memory['vram_reserved_mb']} MB reservados por PyTorch"
        )
    in_use = result.get("speed_in_use")
    if in_use:
        lines.append(
            f"- **Con los filtros de la aplicación:** {in_use['median_tokens_per_sec']} tok/s y "
            f"{in_use['median_ttft_ms']} ms al primer token (medianas)"
        )
    return [*lines, ""]


def _score_lines(result: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for key, title in _SCORE_SECTIONS:
        section = result[key]
        if section is None:
            continue
        rows = [("**Total**", section["overall"])]
        for group in ("language", "suite", "category", "difficulty"):
            rows += list(section.get(f"by_{group}", {}).items())
        lines += [f"### {title}", ""]
        if key == "choice":
            lines += [f"Acertar al azar daría {_pct(section['chance_rate'])}.", ""]
        lines += _table(
            ("Grupo", "Casos", "Aciertos", "Margen (95 %)"),
            [
                (
                    name,
                    str(r["cases"]),
                    _pct(r["rate"]),
                    f"{_pct(r['ci_low'])} a {_pct(r['ci_high'])}",
                )
                for name, r in rows
            ],
        )
    return lines


def _text_lines(result: Mapping[str, Any]) -> list[str]:
    texts = result.get("likelihood")
    if not texts:
        return []
    return [
        "### Predicción de texto no visto",
        "",
        "Menos es mejor.",
        "",
        *_table(
            ("Archivo", "Documentos", "Bits por byte", "Margen (95 %)", "Perplejidad"),
            [
                (
                    name,
                    str(r["documents"]),
                    f"{r['bits_per_byte']:.4f}",
                    f"{r['ci_low']:.4f} a {r['ci_high']:.4f}",
                    f"{r['ppl']:.2f}",
                )
                for name, r in texts.items()
            ],
        ),
    ]


def _quality_lines(result: Mapping[str, Any]) -> list[str]:
    quality = {k: v for k, v in result["quality"].items() if v is not None}
    if not quality:
        return []
    names = {"chat": "Conversación", "completion": "Continuar frases"}
    return [
        "### Calidad de las respuestas",
        "",
        *_table(
            ("Métrica", *(names[k] for k in quality)),
            [
                (label, *(_pct(q[key]) for q in quality.values()))
                for key, label in _QUALITY_LABELS.items()
            ],
        ),
    ]


def result_markdown(result: Mapping[str, Any]) -> str:
    """Informe de una corrida, con los dos ejes por separado."""
    model = result["model"]
    lines = [
        f"# Benchmark CIRYN {result['version']}: {model['release']}",
        "",
        f"- **Modelo:** {model['architecture']}, {model['parameters']:,} parámetros, "
        f"{model['size_mb']} MB en {model['dtype']}, evaluado como `{result['model_kind']}`",
        f"- **SHA-256 del modelo:** `{model['model_sha256']}`",
        f"- **Huella del benchmark:** `{result['fingerprint']}`",
        "",
    ]
    if result.get("partial"):
        lines += ["**Corrida parcial:** no sirve para comparar modelos.", ""]
    lines += _system_lines(result)
    quality = [*_score_lines(result), *_text_lines(result), *_quality_lines(result)]
    if quality:
        lines += [
            "## Eje B. Calidad",
            "",
            f"Semillas: {', '.join(map(str, result['seeds']))}.",
            "",
            *quality,
            "### Alcance",
            "",
            f"- {len(result['needs_human_review'])} casos no tienen regla automática y dependen "
            "de revisión humana.",
            f"- {len(result['skipped'])} casos u opciones se omitieron por no entrar en el "
            "contexto.",
            "",
        ]
    return "\n".join(lines)


def _signed(row: Mapping[str, Any], scale: float, digits: int) -> str:
    values = [f"{scale * row[k]:+.{digits}f}" for k in ("difference", "ci_low", "ci_high")]
    return f"{values[0]} ({values[1]} a {values[2]})"


def _system_comparison(result: Mapping[str, Any]) -> list[str]:
    system = result["system"]
    if system is None:
        return []
    lines = ["## Eje A. Rendimiento", ""]
    if not system["comparable"]:
        names = {"hardware": "el equipo o las versiones", "settings": "las condiciones"}
        changed = " y ".join(names[key] for key in system["changed"])
        return [*lines, f"No se compara: cambiaron {changed}.", ""]
    rows = []
    for run in system["runs"]:
        entry = f"{run['prompt_tokens']} tokens"
        for key, label in (
            ("tokens_per_sec", "Tokens/s (p50)"),
            ("ttft_ms", "Primer token, ms (p50)"),
            ("tpot_p95_ms", "Por token, ms (p95)"),
        ):
            a, b = run[key]
            rows.append((f"{label}, {entry}", f"{a:.1f}", f"{b:.1f}", f"{b / a:.2f}×"))
    a, b = system["ram_peak_mb"]
    rows.append(("RAM máxima, MB", f"{a:.0f}", f"{b:.0f}", f"{b / a:.2f}×"))
    return [
        *lines,
        *_table(("Medida", "Referencia", "Candidato", "Relación"), rows),
        "Dos mediciones del mismo modelo también varían. Una diferencia solo cuenta si es mayor "
        "que esa variación.",
        "",
        *(
            ["**Aviso:** en una de las dos mediciones el procesador ya estaba ocupado.", ""]
            if system["busy"]
            else []
        ),
    ]


def comparison_markdown(result: Mapping[str, Any]) -> str:
    """Informe de una comparación. El rendimiento no influye en el resultado."""
    if result["decided_on"] is None:
        outcome = "sin datos de calidad para decidir"
    else:
        answer = "es mejor" if result["is_better"] else "no demuestra ser mejor"
        outcome = f"el candidato **{answer}**, según {_DECIDED_ON[result['decided_on']]}"
    lines = [
        f"# Comparación en el benchmark {result['version']}",
        "",
        f"- **Referencia:** {result['baseline']['release']}",
        f"- **Candidato:** {result['candidate']['release']}",
        f"- **Resultado con la regla propuesta:** {outcome}",
        "",
        *_system_comparison(result),
        "## Eje B. Calidad",
        "",
    ]
    if not (result["accuracy"] or result["choice"] or result["texts"]):
        lines += ["No se midió.", ""]
    for key, title in _SCORE_SECTIONS:
        section = result[key]
        if section is None:
            continue
        rows = [("**Total**", section["overall"])]
        rows += [*section["by_language"].items(), *section["by_category"].items()]
        lines += [f"### {title}", ""]
        lines += _table(
            ("Grupo", "Casos", "Referencia", "Candidato", "Diferencia (95 %)", "Lectura"),
            [
                (
                    name,
                    str(r["cases"]),
                    _pct(r["baseline"]),
                    _pct(r["candidate"]),
                    _signed(r, 100.0, 1),
                    _VERDICTS[r["verdict"]] + (" (pocos casos)" if r["few_cases"] else ""),
                )
                for name, r in rows
            ],
        )
    if result["texts"]:
        lines += ["### Bits por byte (menos es mejor)", ""]
        if not result["same_tokenizer"]:
            lines += ["Los tokenizadores son distintos: esta comparación solo orienta.", ""]
        lines += _table(
            ("Archivo", "Documentos", "Referencia", "Candidato", "Diferencia (95 %)", "Lectura"),
            [
                (
                    name,
                    str(r["documents"]),
                    f"{r['baseline']:.4f}",
                    f"{r['candidate']:.4f}",
                    _signed(r, 1.0, 4),
                    _VERDICTS[r["verdict"]],
                )
                for name, r in result["texts"].items()
            ],
        )
    return "\n".join(lines)
