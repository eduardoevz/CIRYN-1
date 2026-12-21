"""Resumen de una corrida y comparación entre dos modelos (eje B y resultado conjunto)."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ciryn.benchmark.system import compare_system
from ciryn.benchmark.texts import compare_text_sets, is_text_improvement
from ciryn.evaluation.blind_eval import wilson_confidence_interval

RESULT_FORMAT = "ciryn_benchmark_v1"

# Con menos casos, el margen de error es tan grande que el grupo solo orienta.
MIN_CASES_FOR_VERDICT = 30

_BOOTSTRAP_SAMPLES = 10_000
_GROUPS = ("suite", "category", "language", "difficulty")

Row = Mapping[str, Any]


def _rate(rates: Sequence[float]) -> dict[str, Any]:
    """Acierto medio por caso con intervalo de Wilson al 95 %.

    Cada caso cuenta una vez aunque se repita con varias semillas: repetir la misma pregunta no
    da más información sobre preguntas nuevas.
    """
    hits = sum(rates)
    interval = wilson_confidence_interval(round(hits), len(rates))
    rate = hits / len(rates)
    return {
        "cases": len(rates),
        "rate": round(rate, 4),
        "ci_low": round(min(float(interval["ci_low"]), rate), 4),
        "ci_high": round(max(float(interval["ci_high"]), rate), 4),
    }


def _case_scores(rows: Sequence[Row]) -> dict[str, dict[str, Any]]:
    """Agrupa las semillas: un registro por caso con su fracción de aciertos."""
    scores: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["correct"] is None:
            continue
        entry = scores.setdefault(
            str(row["case_id"]), {**{key: row[key] for key in _GROUPS}, "outcomes": []}
        )
        entry["outcomes"].append(bool(row["correct"]))
    return {
        case_id: {
            **{key: entry[key] for key in _GROUPS},
            "score": statistics.fmean(entry["outcomes"]),
        }
        for case_id, entry in scores.items()
    }


def _accuracy(scores: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    if not scores:
        return None
    result: dict[str, Any] = {"overall": _rate([s["score"] for s in scores.values()])}
    for key in _GROUPS:
        values = sorted({str(s[key]) for s in scores.values() if s[key] is not None})
        if values:
            result[f"by_{key}"] = {
                value: _rate([s["score"] for s in scores.values() if str(s[key]) == value])
                for value in values
            }
    return result


def _mean(rows: Sequence[Row], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row[key] is not None]
    return round(statistics.fmean(values), 4) if values else None


def _quality(rows: Sequence[Row]) -> dict[str, Any] | None:
    if not rows:
        return None
    return {
        "replies": len(rows),
        "language_rate": _mean(rows, "language_ok"),
        "finished_rate": _mean(rows, "finished"),
        "empty_rate": round(sum(row["words"] == 0 for row in rows) / len(rows), 4),
        "loop_rate": _mean(rows, "loop"),
        "rep_2": _mean(rows, "rep_2"),
        "rep_4": _mean(rows, "rep_4"),
        "distinct_2": _mean(rows, "distinct_2"),
        "truncated_rate": _mean(rows, "truncated"),
    }


def summarize(rows: Sequence[Row]) -> dict[str, Any]:
    """Calcula las métricas de una corrida a partir de sus filas."""
    replies = [row for row in rows if row["type"] == "reply"]
    choices = [row for row in rows if row["type"] == "choice"]
    skipped = [row for row in rows if row["type"] == "skipped"]
    reply_scores = _case_scores(replies)
    choice_scores = _case_scores(choices)

    choice = _accuracy(choice_scores)
    if choice is not None:
        choice["chance_rate"] = round(statistics.fmean(float(r["chance"]) for r in choices), 4)
    return {
        "accuracy": _accuracy(reply_scores),
        "choice": choice,
        "quality": {
            kind: _quality([row for row in replies if row["kind"] == kind])
            for kind in ("chat", "completion")
        },
        # Velocidad con los filtros de generación de la aplicación. La del modelo solo se mide
        # aparte, en `system`.
        "speed_in_use": {
            "median_tokens_per_sec": round(
                statistics.median(float(r["tokens_per_sec"]) for r in replies), 2
            ),
            "median_ttft_ms": round(statistics.median(float(r["ttft_ms"]) for r in replies), 2),
            "generated_tokens": sum(int(r["generated_tokens"]) for r in replies),
        }
        if replies
        else None,
        "needs_human_review": sorted(
            {r["case_id"] for r in replies if r["correct"] is None and r["kind"] == "chat"}
        ),
        "skipped": [{"case_id": r["case_id"], "reason": r["reason"]} for r in skipped],
        "case_scores": reply_scores,
        "choice_scores": choice_scores,
    }


def _paired_difference(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Diferencia `candidato - referencia` con intervalo al 95 % (bootstrap por caso)."""
    diffs = np.asarray([b - a for a, b in pairs], dtype=np.float64)
    rng = np.random.default_rng(0)
    samples = rng.integers(0, len(diffs), size=(_BOOTSTRAP_SAMPLES, len(diffs)))
    low, high = np.percentile(diffs[samples].mean(axis=1), [2.5, 97.5])
    verdict = "better" if low > 0 else "worse" if high < 0 else "no_clear_difference"
    return {
        "cases": len(diffs),
        "baseline": round(statistics.fmean(a for a, _ in pairs), 4),
        "candidate": round(statistics.fmean(b for _, b in pairs), 4),
        "difference": round(float(diffs.mean()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "verdict": verdict,
        "few_cases": len(diffs) < MIN_CASES_FOR_VERDICT,
    }


def _compare_scores(
    base: Mapping[str, Mapping[str, Any]], cand: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    common = sorted(set(base) & set(cand))
    if not common:
        return None

    def difference(ids: Sequence[str]) -> dict[str, Any]:
        return _paired_difference([(base[c]["score"], cand[c]["score"]) for c in ids])

    result: dict[str, Any] = {"overall": difference(common)}
    for key in ("language", "category"):
        groups: dict[str, list[str]] = {}
        for case_id in common:
            groups.setdefault(str(base[case_id][key]), []).append(case_id)
        result[f"by_{key}"] = {name: difference(ids) for name, ids in sorted(groups.items())}
    result["cases_not_shared"] = len(set(base) ^ set(cand))
    return result


def _check_comparable(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    for name, result in (("referencia", baseline), ("candidato", candidate)):
        if result.get("format") != RESULT_FORMAT:
            raise ValueError(f"El resultado de {name} no es de este benchmark")
        if result.get("partial"):
            raise ValueError(f"El resultado de {name} es parcial (`--limit`) y no se compara")
    if baseline["model_kind"] != candidate["model_kind"]:
        raise ValueError(
            "Un modelo `base` y uno `chat` no se comparan: no reciben las mismas pruebas"
        )
    if baseline["fingerprint"] != candidate["fingerprint"]:
        raise ValueError(
            "Los resultados no son comparables: cambiaron los casos, las semillas, la generación "
            f"o la puntuación (versiones {baseline['version']} y {candidate['version']})"
        )


def compare(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Compara dos resultados de la misma versión del benchmark.

    `is_better` aplica la regla propuesta. En un modelo `chat` deciden los aciertos: el total
    sube más que el margen de error, con casos suficientes, y ninguna categoría baja más que el
    suyo. En un modelo `base` deciden los bits por byte: algún idioma mejora y ninguno empeora.
    El rendimiento se informa aparte y no decide.
    """
    _check_comparable(baseline, candidate)
    accuracy = _compare_scores(baseline["case_scores"], candidate["case_scores"])
    choice = _compare_scores(baseline["choice_scores"], candidate["choice_scores"])
    texts = compare_text_sets(baseline.get("likelihood") or {}, candidate.get("likelihood") or {})
    system = compare_system(baseline.get("system"), candidate.get("system"))
    same_tokenizer = (
        baseline["model"]["tokenizer_sha256"] == candidate["model"]["tokenizer_sha256"]
    )

    decided_on: str | None = None
    regressions: list[str] = []
    is_better = False
    # Con otro tokenizador los bits por byte solo orientan, así que no deciden.
    if texts and same_tokenizer and baseline["model_kind"] == "base":
        decided_on = "bits_per_byte"
        regressions = [name for name, row in texts.items() if row["verdict"] == "worse"]
        is_better = is_text_improvement(list(texts.values()))
    elif accuracy or choice:
        decided_on = "accuracy" if accuracy else "choice"
        main = accuracy or choice
        assert main is not None
        regressions = [
            name for name, row in main["by_category"].items() if row["verdict"] == "worse"
        ]
        total = main["overall"]
        is_better = total["verdict"] == "better" and not total["few_cases"] and not regressions
    elif not texts and system is None:
        raise ValueError("Los dos resultados no tienen mediciones en común")
    return {
        "version": baseline["version"],
        "fingerprint": baseline["fingerprint"],
        "baseline": baseline["model"],
        "candidate": candidate["model"],
        "decided_on": decided_on,
        "is_better": is_better,
        "regressions": regressions,
        "accuracy": accuracy,
        "choice": choice,
        "texts": texts,
        "same_tokenizer": same_tokenizer,
        "quality": {"baseline": baseline["quality"], "candidate": candidate["quality"]},
        "system": system,
    }
