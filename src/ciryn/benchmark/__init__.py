"""Benchmark de CIRYN: las mismas pruebas para cualquier modelo, en dos ejes separados.

Eje A, rendimiento (`system`). Eje B, calidad (`cases`, `scoring`, `texts` y `report`).
"""

from ciryn.benchmark.cases import (
    BenchCase,
    BenchmarkConfig,
    benchmark_fingerprint,
    content_sha256,
    count_against_goals,
    load_benchmark_config,
    load_suites,
    parse_suite,
)
from ciryn.benchmark.markdown import comparison_markdown, result_markdown
from ciryn.benchmark.report import RESULT_FORMAT, compare, summarize
from ciryn.benchmark.runner import CirynAdapter, ModelAdapter, ModelKind, Reply, run_cases
from ciryn.benchmark.system import SystemSpec, measure_system
from ciryn.benchmark.texts import TextSet, evaluate_text_set, load_text_set

__all__ = [
    "RESULT_FORMAT",
    "BenchCase",
    "BenchmarkConfig",
    "CirynAdapter",
    "ModelAdapter",
    "ModelKind",
    "Reply",
    "SystemSpec",
    "TextSet",
    "benchmark_fingerprint",
    "compare",
    "comparison_markdown",
    "content_sha256",
    "count_against_goals",
    "evaluate_text_set",
    "load_benchmark_config",
    "load_suites",
    "load_text_set",
    "measure_system",
    "parse_suite",
    "result_markdown",
    "run_cases",
    "summarize",
]
