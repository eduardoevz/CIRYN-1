"""Pruebas del Criterio 4 y humo de `scripts/evaluate_base_50m.py` (Fase 19)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ciryn.config import ModelConfig, load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "evaluate_base_50m", REPO_ROOT / "scripts" / "evaluate_base_50m.py"
)
assert _spec is not None and _spec.loader is not None
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _passing() -> dict[str, Any]:
    return {
        "tokens_trained": 984_547_328,
        "v1": {
            "es": {"ppl": 35.0, "ppl_ci95_high": 45.99},
            "en": {"ppl": 40.0, "ppl_ci95_high": 52.07},
        },
        "v2": {"es": {"ppl": 21.758}, "en": {"ppl": 23.508}},
        "language_matches": 19,
        "empty_responses": 0,
        "rep_4": 0.01,
        "distinct_2": 0.90,
    }


def test_criterion_4_passes_at_thresholds() -> None:
    assert all(ev.check_criterion_4(**_passing()).values())


@pytest.mark.parametrize(
    ("path", "value", "check"),
    [
        (("tokens_trained",), 984_547_327, "tokens_exactos"),
        (("v1", "es", "ppl"), 35.01, "v1_ppl_es"),
        (("v1", "en", "ppl"), 40.01, "v1_ppl_en"),
        (("v1", "es", "ppl_ci95_high"), 46.00, "v1_ic95_es"),
        (("v1", "en", "ppl_ci95_high"), 52.08, "v1_ic95_en"),
        (("v2", "es", "ppl"), 19.59, "v2_banda_es"),
        (("v2", "es", "ppl"), 23.91, "v2_banda_es"),
        (("v2", "en", "ppl"), 21.19, "v2_banda_en"),
        (("v2", "en", "ppl"), 25.91, "v2_banda_en"),
        (("language_matches",), 18, "idioma"),
        (("empty_responses",), 1, "sin_respuestas_vacias"),
        (("rep_4",), 0.0101, "rep_4"),
        (("distinct_2",), 0.8999, "distinct_2"),
    ],
)
def test_criterion_4_fails_only_the_broken_check(
    path: tuple[str, ...], value: float, check: str
) -> None:
    data = _passing()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert [k for k, ok in ev.check_criterion_4(**data).items() if not ok] == [check]


@pytest.mark.parametrize(("lang", "ppl"), [("es", 19.6), ("es", 23.9), ("en", 21.2), ("en", 25.9)])
def test_criterion_4_v2_band_includes_ends(lang: str, ppl: float) -> None:
    data = _passing()
    data["v2"][lang]["ppl"] = ppl
    assert ev.check_criterion_4(**data)[f"v2_banda_{lang}"]


def _synthetic_checkpoint(tmp_path: Path) -> tuple[ModelConfig, str]:
    config = ModelConfig(
        name="smoke",
        vocab_size=16384,
        n_layers=1,
        d_model=64,
        n_heads=2,
        n_kv_heads=1,
        d_ff=128,
        max_seq_len=1024,
    )
    sha = CIRYNTransformer(config).save_safetensors(
        tmp_path / "model.safetensors",
        extra_metadata={"tokens_seen": "123", "global_step": "7"},
    )
    (tmp_path / "checksums.json").write_text(json.dumps({"model.safetensors": sha}))
    return config, sha


def test_load_verified_model_reads_metadata_and_detects_corruption(tmp_path: Path) -> None:
    config, sha = _synthetic_checkpoint(tmp_path)

    _, model_sha, tokens, step = ev.load_verified_model(tmp_path, config)
    assert (model_sha, tokens, step) == (sha, 123, 7)

    with (tmp_path / "model.safetensors").open("ab") as fh:
        fh.write(b"0")
    with pytest.raises(ValueError, match="Corrupción"):
        ev.load_verified_model(tmp_path, config)


@pytest.mark.skipif(
    importlib.util.find_spec("fast_langdetect") is None, reason="requiere extra `data`"
)
def test_smoke_evaluate_synthetic_checkpoint(tmp_path: Path) -> None:
    config, sha = _synthetic_checkpoint(tmp_path)
    rng = np.random.default_rng(0)
    for lang in ("es", "en"):
        rng.integers(16, 16384, size=2100, dtype=np.uint16).tofile(tmp_path / f"test_{lang}.bin")
    eval_cfg = load_project_config(
        REPO_ROOT / "configs/base.yaml",
        override_paths=(REPO_ROOT / "configs/eval/base_eval.yaml",),
        env={},
    ).evaluation
    assert eval_cfg is not None
    eval_cfg = eval_cfg.model_copy(update={"max_new_tokens": 4})

    model, model_sha, tokens, step = ev.load_verified_model(tmp_path, config)
    results = ev.run_evaluation(
        model,
        CIRYNTokenizer.from_dir(REPO_ROOT / eval_cfg.tokenizer_dir, verify_checksum=True),
        eval_cfg,
        tokens_trained=tokens,
        v1_dir=tmp_path,
        v2_dir=tmp_path,
        batch_size_v1=4,
        batch_size_v2=2,
        seed=42,
    )

    assert results["perplexity"]["v1"]["es"]["blocks_evaluated"] == 4
    assert results["perplexity"]["v2"]["en"]["blocks_evaluated"] == 2
    assert len(results["generation"]["samples"]) == 20
    assert not results["criterion_4"]["automatic_checks_passed"]
    assert str(tmp_path) not in json.dumps(results)
    header = {
        "experiment_id": "x",
        "git_commit": "y",
        "model_sha256": model_sha,
        "global_step": step,
    }
    summary = ev.render_summary({**header, **results})
    assert "### 20. [en]" in summary
    assert "- Paso global: `7`" in summary
    assert "- idioma correcto: `" in summary


def test_render_summary_keeps_nested_fence_and_shows_review() -> None:
    continuation = "antes\n```python\nx = 1\n"
    summary = ev.render_summary(
        {
            "experiment_id": "x",
            "git_commit": "y",
            "model_sha256": "z",
            "global_step": 1,
            "tokens_trained": 1,
            "perplexity": {},
            "criterion_4": {
                "checks": {},
                "human_coherence_review": {
                    "status": "aprobada_con_observaciones",
                    "reviewer": "R",
                    "date": "2026-12-28",
                    "notes": "nota",
                },
            },
            "generation": {
                "aggregates": {"overall": {"mean_rep_4": 0, "mean_distinct_2": 1}},
                "language_matches": 1,
                "empty_responses": 0,
                "samples": [{"expected_lang": "es", "prompt": "p", "continuation": continuation}],
            },
        }
    )

    assert f"````text\n{continuation}\n````" in summary
    assert "APROBADA CON OBSERVACIONES (R, 2026-12-28)" in summary
    assert "- notas de la revisión: nota" in summary


def test_render_summary_shows_pending_review() -> None:
    summary = ev.render_summary(
        {
            "experiment_id": "x",
            "git_commit": "y",
            "model_sha256": "z",
            "global_step": 1,
            "tokens_trained": 1,
            "perplexity": {},
            "criterion_4": {"checks": {}, "human_coherence_review": "pendiente"},
            "generation": {
                "aggregates": {"overall": {"mean_rep_4": 0, "mean_distinct_2": 1}},
                "language_matches": 0,
                "empty_responses": 0,
                "samples": [],
            },
        }
    )

    assert "- coherencia (revisión humana): PENDIENTE" in summary
