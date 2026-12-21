"""Pruebas del benchmark: casos, puntuación, ejecución, comparación y suite ciega."""

from __future__ import annotations

import importlib.util
import json
import math
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from ciryn.benchmark import (
    RESULT_FORMAT,
    BenchCase,
    BenchmarkConfig,
    CirynAdapter,
    Reply,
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
from ciryn.benchmark.cases import DecodingSpec
from ciryn.benchmark.runner import case_seed
from ciryn.benchmark.scoring import has_loop, language_matches, score_reply, text_metrics
from ciryn.benchmark.system import SystemSpec, compare_system
from ciryn.benchmark.texts import TextSet, compare_text_sets
from ciryn.config import ModelConfig
from ciryn.evaluation import (
    compute_file_sha256,
    evaluate_blind_suite_results,
    evaluate_memmap_perplexity,
    load_sealed_blind_suite,
)
from ciryn.model import CIRYNTransformer
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training.dataset import MemmapDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
CONFIG_PATH = REPO_ROOT / "configs" / "eval" / "benchmark_v0.yaml"
CONFIG_V1 = REPO_ROOT / "configs" / "eval" / "benchmark_v1.yaml"


needs_langdetect = pytest.mark.skipif(
    importlib.util.find_spec("fast_langdetect") is None, reason="requiere extra `data`"
)


def _item(case_id: str = "q1", **extra: Any) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": "facts",
        "language": "es",
        "question": "¿Cuál es la capital de Francia?",
        "expected_answers": ["París"],
        **extra,
    }


def _case(**extra: Any) -> BenchCase:
    return parse_suite({"items": [_item(**extra)]}, name="s")[0]


def _config(**extra: Any) -> BenchmarkConfig:
    chat = {"max_new_tokens": 8, "temperature": 0.7}
    return BenchmarkConfig.model_validate(
        {
            "version": "t",
            "seeds": [1, 2],
            "system_prompt_es": "Eres CIRYN-1.",
            "system_prompt_en": "You are CIRYN-1.",
            "decoding": {"chat": chat, "completion": chat},
            "suites": [{"name": "s", "path": "s.yaml"}],
            **extra,
        }
    )


class FakeAdapter:
    """Modelo de mentira: responde lo que se le indica para cada caso."""

    device = torch.device("cpu")

    def __init__(
        self, replies: dict[str, str], *, max_context: int = 512, nats_per_byte: float = 1.0
    ) -> None:
        self.replies = replies
        self.max_context = max_context
        self.nats_per_byte = nats_per_byte
        self.seen: list[str] = []
        self.timed: list[tuple[int, int]] = []

    def describe(self) -> dict[str, Any]:
        return {
            "release": "falso",
            "architecture": "Falso",
            "parameters": 1,
            "size_mb": 1.0,
            "dtype": "float32",
            "model_sha256": "0" * 64,
            "tokenizer_sha256": "t",
        }

    def reply(self, case: BenchCase, decoding: DecodingSpec, seed: int) -> Reply:
        self.seen.append(case.case_id)
        return Reply(self.replies.get(case.case_id, "no"), True, 3, 1.0, 10.0)

    def option_scores(
        self, case: BenchCase, options: Sequence[str], *, chat: bool
    ) -> list[float] | None:
        return [-float(idx) for idx in range(len(options))]

    def text_nats(self, text: str) -> tuple[float, int]:
        return self.nats_per_byte * len(text.encode("utf-8")), len(text.split())

    def step_times(self, prompt_tokens: int, new_tokens: int) -> list[float]:
        """20 ms hasta el primer token y 2 ms por token, salvo el último, que tarda 50."""
        self.timed.append((prompt_tokens, new_tokens))
        return [20.0, *[2.0] * (new_tokens - 2), 50.0]


def _result(adapter: FakeAdapter, cases: list[BenchCase], **extra: Any) -> dict[str, Any]:
    config = _config()
    kind = extra.pop("model_kind", "chat")
    return {
        "format": RESULT_FORMAT,
        "version": config.version,
        "fingerprint": "f",
        "partial": False,
        "seeds": list(config.seeds),
        "model_kind": kind,
        "model": adapter.describe(),
        "likelihood": None,
        "system": None,
        **summarize(list(run_cases(adapter, config, cases, model_kind=kind))),
        **extra,
    }


# --- Casos ----------------------------------------------------------------------------------


def test_v0_loads_historical_suites_and_reports_missing_cases() -> None:
    config = load_benchmark_config(CONFIG_PATH)
    cases, hashes = load_suites(config, REPO_ROOT)
    counts = count_against_goals(cases, config.goals)

    assert (counts["chat_cases"], counts["completion_cases"]) == (120, 20)
    assert set(hashes) == {"chat_v1", "factual_v1", "completion_v1"}
    assert {k: v["missing"] for k, v in counts["languages"].items()} == {"es": 40, "en": 40}
    assert {k: v["missing"] for k, v in counts["groups"].items()} == {
        "instructions": 40,
        "coherence": 30,
    }
    assert sum(counts["without_rule"].values()) == 50


def test_v1_meets_the_goals_and_only_adds_cases_to_v0() -> None:
    v0_config, v1_config = load_benchmark_config(CONFIG_PATH), load_benchmark_config(CONFIG_V1)
    v0, v0_hashes = load_suites(v0_config, REPO_ROOT)
    v1, v1_hashes = load_suites(v1_config, REPO_ROOT)
    counts = count_against_goals(v1, v1_config.goals)

    assert (counts["chat_cases"], counts["completion_cases"]) == (200, 20)
    assert all(row["missing"] == 0 for row in counts["languages"].values())
    assert all(row["missing"] == 0 for row in counts["groups"].values())
    new = [c for c in v1 if c.suite == "v1_ext"]
    assert len(new) == 80 and all(c.check != "none" for c in new)
    # Una versión cerrada no cambia: v1 conserva los casos de v0 tal cual.
    assert {k: v for k, v in v1_hashes.items() if k in v0_hashes} == v0_hashes
    assert {c.case_id for c in v0} < {c.case_id for c in v1}
    assert benchmark_fingerprint(v0_config, v0_hashes) != benchmark_fingerprint(
        v1_config, v1_hashes
    )


def test_historical_language_switch_uses_the_language_of_the_question() -> None:
    config = load_benchmark_config(CONFIG_PATH)
    cases = {c.case_id: c for c in load_suites(config, REPO_ROOT)[0]}
    switch = cases["sw_es_to_en_01"]
    assert (switch.input_language, switch.language, switch.check) == ("es", "en", "language")
    assert cases["abs_es_01"].check == "abstention"
    assert "[Contexto local]" in cases["ext_es_01"].last_user_message


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": ""}, "no tiene `id`"),
        ({"language": "fr"}, "'es' o 'en'"),
        ({"question": " "}, "mensaje vacío"),
        ({"expected_answers": "París"}, "lista de textos"),
        ({"check": "magia"}, "`check` desconocido"),
        ({"check": "answer", "expected_answers": []}, "necesita `expected_answers`"),
        ({"check": "format"}, "`max_words` o `list_items`"),
        ({"max_words": 0}, "entero >= 1"),
        ({"messages": [{"role": "assistant", "content": "Hola"}]}, "mensaje del usuario"),
    ],
)
def test_invalid_cases_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_suite({"items": [{**_item(), **changes}]}, name="s")


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="repetido"):
        parse_suite({"cases": [_item(), _item()]}, name="s")


def test_fingerprint_changes_with_anything_that_affects_the_result() -> None:
    base = benchmark_fingerprint(_config(), {"s": "a"})
    assert benchmark_fingerprint(_config(), {"s": "a"}) == base
    assert benchmark_fingerprint(_config(), {"s": "b"}) != base
    assert benchmark_fingerprint(_config(seeds=[1]), {"s": "a"}) != base
    assert benchmark_fingerprint(_config(checks={"x": "none"}), {"s": "a"}) != base


# --- Puntuación -----------------------------------------------------------------------------


def test_answer_rejects_contradictions_and_format_errors() -> None:
    case = _case(forbidden_answers=["Madrid"], max_words=4)
    assert score_reply(case, "Es París.") is True
    assert score_reply(case, "París o Madrid") is False
    assert score_reply(case, "La capital de Francia es París.") is False
    assert score_reply(case, "") is False


def test_format_and_abstention_checks() -> None:
    listing = _case(expected_answers=[], list_items=2)
    assert listing.check == "format"
    assert score_reply(listing, "1. Sol\n2. Viento") is True
    assert score_reply(listing, "- Sol\n- Viento\n- Agua") is False
    assert score_reply(_case(expected_answers=[]), "lo que sea") is None
    abstention = _case(expected_answers=[], check="abstention")
    assert score_reply(abstention, "No lo sé con certeza.") is True
    assert score_reply(abstention, "Fueron 40 millones.") is False


def test_loops_and_repetition_are_measured_in_words() -> None:
    assert has_loop("muy muy muy bien".split())
    assert has_loop("a b c a b c a b c".split())
    assert not has_loop("a b c a b c d".split())
    assert not has_loop("el sol sale y el sol se pone".split())
    assert text_metrics("")["words"] == 0
    assert text_metrics("uno dos uno dos")["rep_2"] == pytest.approx(1 / 3, abs=1e-4)


@needs_langdetect
def test_language_is_undecided_for_short_replies() -> None:
    assert language_matches("1911.", "es") is None
    assert language_matches("El agua es importante para todos los seres vivos.", "es") is True
    assert language_matches("Water is important for all living things on Earth.", "es") is False


# --- Ejecución y resumen --------------------------------------------------------------------


def test_run_scores_every_seed_and_counts_each_case_once() -> None:
    cases = [_case(id="a"), _case(id="b")]
    result = _result(FakeAdapter({"a": "París", "b": "Roma"}), cases)
    overall = result["accuracy"]["overall"]
    assert (overall["cases"], overall["rate"]) == (2, 0.5)
    assert overall["ci_low"] < 0.5 < overall["ci_high"]
    assert result["quality"]["chat"]["replies"] == 4


def test_base_model_only_gets_choices_and_completions() -> None:
    chat = [_case(id="a", forbidden_answers=["Roma", "Berlín"]), _case(id="b")]
    completion = parse_suite({"prompts_es": ["El sol"]}, name="c", kind="completion")
    adapter = FakeAdapter({})
    result = _result(adapter, [*chat, *completion], model_kind="base")
    assert set(adapter.seen) == {"c_es_01"}
    assert result["accuracy"] is None
    assert result["choice"]["overall"]["cases"] == 1
    assert result["choice"]["chance_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_cases_that_need_more_context_are_reported_as_skipped() -> None:
    result = _result(FakeAdapter({}, max_context=512), [_case(id="a", min_context=1024)])
    assert result["skipped"] == [{"case_id": "a", "reason": "min_context"}]
    assert result["accuracy"] is None


def test_adding_cases_does_not_change_the_seed_of_the_others() -> None:
    assert case_seed(42, "a") == case_seed(42, "a")
    assert len({case_seed(42, "a"), case_seed(43, "a"), case_seed(42, "b")}) == 3


# --- Comparación ----------------------------------------------------------------------------


def test_compare_detects_improvement_regression_and_ties() -> None:
    cases = [_case(id=f"c{i}", category="x" if i < 20 else "y") for i in range(40)]
    none = _result(FakeAdapter({}), cases)
    most = _result(FakeAdapter({f"c{i}": "París" for i in range(30)}), cases)

    better = compare(none, most)
    assert better["accuracy"]["overall"]["verdict"] == "better"
    assert better["is_better"] is True
    assert better["accuracy"]["by_category"]["x"]["few_cases"] is True
    assert compare(most, none)["regressions"] == ["x", "y"]
    assert compare(most, most)["accuracy"]["overall"]["verdict"] == "no_clear_difference"
    assert "es mejor" in comparison_markdown(better)
    assert "Total" in result_markdown(most)


def test_a_category_that_gets_worse_blocks_the_improvement() -> None:
    cases = [_case(id=f"c{i}", category="x" if i < 40 else "y") for i in range(50)]
    old = _result(FakeAdapter({f"c{i}": "París" for i in range(40, 50)}), cases)
    new = _result(FakeAdapter({f"c{i}": "París" for i in range(40)}), cases)
    result = compare(old, new)
    assert result["accuracy"]["overall"]["verdict"] == "better"
    assert (result["regressions"], result["is_better"]) == (["y"], False)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fingerprint": "otra"}, "no son comparables"),
        ({"partial": True}, "parcial"),
        ({"format": "otro"}, "no es de este benchmark"),
        ({"model_kind": "base"}, "no se comparan"),
    ],
)
def test_compare_refuses_results_that_are_not_equivalent(
    changes: dict[str, Any], message: str
) -> None:
    result = _result(FakeAdapter({"q1": "París"}), [_case()])
    with pytest.raises(ValueError, match=message):
        compare(result, {**result, **changes})


# --- Modelos reales, con dos arquitecturas distintas ----------------------------------------


def _checkpoint(root: Path, *, d_model: int, n_kv_heads: int, max_seq_len: int) -> Path:
    cfg = ModelConfig(
        name=f"CIRYN-1-Test{d_model}",
        vocab_size=16384,
        n_layers=1,
        d_model=d_model,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        d_ff=128,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    torch.manual_seed(3)
    folder = root / cfg.name
    folder.mkdir(parents=True)
    CIRYNTransformer(cfg).save_safetensors(folder / "model.safetensors")
    (folder / "config_resolved.json").write_text(
        json.dumps({"model": cfg.model_dump(mode="json")}), encoding="utf-8", newline="\n"
    )
    names = ("model.safetensors", "config_resolved.json")
    (folder / "checksums.json").write_text(
        json.dumps({name: compute_file_sha256(folder / name) for name in names}),
        encoding="utf-8",
        newline="\n",
    )
    return folder


@pytest.mark.parametrize(("d_model", "n_kv_heads", "context"), [(64, 4, 128), (128, 2, 256)])
def test_adapter_reads_the_architecture_from_the_checkpoint(
    tmp_path: Path, d_model: int, n_kv_heads: int, context: int
) -> None:
    folder = _checkpoint(tmp_path, d_model=d_model, n_kv_heads=n_kv_heads, max_seq_len=context)
    config = _config()
    adapter = CirynAdapter(folder, TOK_DIR, config, threads=2)
    assert adapter.max_context == context
    assert str(tmp_path) not in json.dumps(adapter.describe())

    case = _case(forbidden_answers=["Roma"])
    first = adapter.reply(case, config.decoding["chat"], 5)
    assert first.text == adapter.reply(case, config.decoding["chat"], 5).text
    assert 1 <= first.generated_tokens <= 8


def test_option_scores_match_the_model_probabilities(tmp_path: Path) -> None:
    folder = _checkpoint(tmp_path, d_model=64, n_kv_heads=4, max_seq_len=128)
    adapter = CirynAdapter(folder, TOK_DIR, _config(), threads=2)
    case = _case()
    scores = adapter.option_scores(case, ["París", "Roma"], chat=False)

    prompt = adapter.tokenizer.encode(case.last_user_message)
    for option, score in zip((" París", " Roma"), scores or [], strict=True):
        ids = prompt + adapter.tokenizer.encode(option)
        log_probs = torch.log_softmax(adapter.model(torch.tensor([ids])).logits[0].float(), -1)
        total = sum(float(log_probs[i - 1, ids[i]]) for i in range(len(prompt), len(ids)))
        assert score == pytest.approx(total / len(option.encode("utf-8")), abs=1e-5)
    assert adapter.option_scores(case, ["París " * 200], chat=False) is None


def test_block_perplexity_matches_the_published_method(tmp_path: Path) -> None:
    folder = _checkpoint(tmp_path, d_model=64, n_kv_heads=4, max_seq_len=64)
    adapter = CirynAdapter(folder, TOK_DIR, _config(), threads=2)
    ids = adapter.tokenizer.encode("El agua es importante para los seres vivos. " * 40)
    split = tmp_path / "test_es.bin"
    np.asarray(ids, dtype=np.uint16).tofile(split)
    with MemmapDataset(split, seq_len=32) as dataset:
        known = evaluate_memmap_perplexity(
            adapter.model, dataset, split_name="test_es", language="es", max_blocks=6
        )
    ours = adapter.block_perplexity(split, seq_len=32, max_blocks=6)
    assert ours == pytest.approx(known.ppl, rel=1e-4)


@pytest.mark.parametrize("words", [3, 40, 200])
def test_text_nats_scores_every_token_once_with_enough_context(tmp_path: Path, words: int) -> None:
    folder = _checkpoint(tmp_path, d_model=64, n_kv_heads=4, max_seq_len=64)
    adapter = CirynAdapter(folder, TOK_DIR, _config(), threads=2)
    text = " ".join(f"palabra{i}" for i in range(words))
    ids = [adapter.tokenizer.eos_id, *adapter.tokenizer.encode(text)]

    # Cuenta a mano: en qué ventana de 64, con salto de 32, se puntúa cada token.
    expected = 0.0
    for pos in range(1, len(ids)):
        begin = 0 if pos < 64 else 32 * ((pos - 64) // 32 + 1)
        assert pos - begin >= min(pos, 32)
        logits = adapter.model(torch.tensor([ids[begin:pos]])).logits[0, -1].float()
        expected -= float(torch.log_softmax(logits, -1)[ids[pos]])
    nats, tokens = adapter.text_nats(text)
    assert tokens == len(ids) - 1
    assert nats == pytest.approx(expected, rel=1e-4)


def test_step_times_uses_the_cache_and_times_every_token(tmp_path: Path) -> None:
    folder = _checkpoint(tmp_path, d_model=64, n_kv_heads=4, max_seq_len=128)
    adapter = CirynAdapter(folder, TOK_DIR, _config(), threads=2)
    lengths: list[int] = []
    adapter.model.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    times = adapter.step_times(32, 5)
    assert lengths == [32, 1, 1, 1, 1]
    assert len(times) == 5 and min(times) > 0


# --- Eje A: rendimiento ---------------------------------------------------------------------


def test_system_discards_warmup_and_keeps_slow_tokens_visible() -> None:
    model = FakeAdapter({}, max_context=256)
    spec = SystemSpec(prompt_tokens=(128, 250), new_tokens=11, warmup_runs=3, trials=5)
    result = measure_system(model, spec)
    assert model.timed == [(128, 8)] * 3 + [(128, 11)] * 5

    run, too_long = result["runs"]
    assert too_long == {"prompt_tokens": 250, "skipped": "no entra en el contexto"}
    assert run["ttft_ms"]["p50"] == 20.0
    # Uno de cada diez tokens tarda 50 ms: el promedio por vuelta (6.8) lo escondería.
    assert (run["tpot_ms"]["p50"], run["tpot_ms"]["p95"]) == (2.0, 50.0)
    assert run["tokens_per_sec"]["p50"] == pytest.approx(1000 * 10 / 68, abs=1e-3)
    assert result["memory"]["ram_peak_mb"] > 0
    assert result["memory"]["vram_reserved_mb"] is None


def test_a_busy_computer_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SystemSpec(prompt_tokens=(16,), new_tokens=4)
    results = []
    for load in (5.0, 60.0):
        monkeypatch.setattr("psutil.cpu_percent", lambda interval, load=load: load)
        measured = measure_system(FakeAdapter({}), spec)
        results.append(_result(FakeAdapter({"q1": "París"}), [_case()], system=measured))
    quiet, busy = results
    assert "Aviso" not in result_markdown(quiet)
    assert "60 %" in result_markdown(busy)
    assert "Aviso" not in comparison_markdown(compare(quiet, quiet))
    assert "Aviso" in comparison_markdown(compare(quiet, busy))


def test_system_is_only_compared_on_the_same_hardware() -> None:
    result = measure_system(FakeAdapter({}), SystemSpec(prompt_tokens=(16,), new_tokens=4))
    same = compare_system(result, result)
    assert same is not None and same["comparable"] is True
    other = {**result, "hardware": {**result["hardware"], "threads": -1}}
    assert compare_system(result, other) == {"comparable": False, "changed": ["hardware"]}
    assert compare_system(result, None) is None


# --- Bits por byte --------------------------------------------------------------------------


def _texts() -> TextSet:
    return TextSet(tuple(f"documento número {i} con texto" for i in range(20)), "h")


def test_bits_per_byte_divides_by_the_bytes_of_the_original_text() -> None:
    texts = TextSet(("ñandú", "sol"), "h")  # 7 + 3 bytes
    result = evaluate_text_set(FakeAdapter({}, nats_per_byte=math.log(2.0)), texts)
    assert (result["bytes"], result["bits_per_byte"]) == (10, 1.0)
    assert [row[1] for row in result["per_document"]] == [7, 3]
    assert "ñandú" not in json.dumps(result, ensure_ascii=False)


def test_text_sets_recover_documents_and_pick_them_evenly(tmp_path: Path) -> None:
    tokenizer = CIRYNTokenizer.from_dir(TOK_DIR)
    documents = [f"El documento {i} habla del año 19{i:02d}." for i in range(10)]
    ids = [t for doc in documents for t in tokenizer.encode(doc, add_eos=True)]
    np.asarray(ids, dtype=np.uint16).tofile(tmp_path / "t.bin")
    lines = [json.dumps({"text": doc}, ensure_ascii=False) for doc in documents]
    (tmp_path / "t.jsonl").write_text("\n".join(lines), encoding="utf-8")

    from_bin = load_text_set(tmp_path / "t.bin", tokenizer, max_documents=100)
    assert from_bin.documents == tuple(documents)
    assert from_bin == load_text_set(tmp_path / "t.jsonl", tokenizer, max_documents=100)
    few = load_text_set(tmp_path / "t.bin", tokenizer, max_documents=5)
    assert few.documents == tuple(documents[::2])
    assert few.sha256 != from_bin.sha256


def test_base_models_are_decided_by_bits_per_byte() -> None:
    cases = parse_suite({"prompts_es": ["El sol"]}, name="c", kind="completion")

    def result(nats_per_byte: float) -> dict[str, Any]:
        adapter = FakeAdapter({}, nats_per_byte=nats_per_byte)
        measured = evaluate_text_set(adapter, _texts())
        likelihood = {"test_es": measured, "test_en": measured}
        return _result(adapter, cases, model_kind="base", likelihood=likelihood)

    old, new = result(1.2), result(1.0)
    better = compare(old, new)
    assert (better["decided_on"], better["is_better"]) == ("bits_per_byte", True)
    assert better["texts"]["test_es"]["difference"] < 0
    assert compare(new, old)["regressions"] == ["test_en", "test_es"]
    assert compare(old, old)["is_better"] is False
    assert "según los bits por byte" in comparison_markdown(better)

    # Con otro tokenizador se informa, pero no decide.
    new["model"]["tokenizer_sha256"] = "otro"
    unsure = compare(old, new)
    assert (unsure["decided_on"], unsure["is_better"]) == (None, False)
    assert "solo orienta" in comparison_markdown(unsure)


def test_texts_must_be_the_same_in_both_results() -> None:
    measured = evaluate_text_set(FakeAdapter({}), _texts())
    with pytest.raises(ValueError, match="no son los mismos"):
        compare_text_sets({"test_es": measured}, {"test_es": {**measured, "sha256": "x"}})


def test_few_cases_are_not_enough_to_be_better() -> None:
    cases = [_case(id=f"c{i}") for i in range(10)]
    right = {f"c{i}": "París" for i in range(10)}
    result = compare(_result(FakeAdapter({}), cases), _result(FakeAdapter(right), cases))
    assert result["accuracy"]["overall"]["verdict"] == "better"
    assert result["is_better"] is False


# --- Script ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_benchmark", REPO_ROOT / "scripts" / "run_benchmark.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module  # `dataclass` busca el módulo por su nombre
    spec.loader.exec_module(module)
    return module


def _blind_files(folder: Path) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    suite = folder / "suite.yaml"
    items = [_item(f"blind_{i}", question=f"PREGUNTA-SECRETA {i}") for i in range(3)]
    suite.write_text(yaml.safe_dump({"items": items}, allow_unicode=True), encoding="utf-8")
    seal = folder / "seal.yaml"
    seal.write_text(
        yaml.safe_dump({"sha256": compute_file_sha256(suite), "item_count": 3}), encoding="utf-8"
    )
    return suite, seal


@needs_langdetect
def test_blind_run_keeps_questions_and_replies_out_of_the_public_folder(
    tmp_path: Path, cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _checkpoint(tmp_path / "m", d_model=64, n_kv_heads=4, max_seq_len=512)
    private = tmp_path / "private"
    suite, seal = _blind_files(private)
    public = tmp_path / "experiments"
    args = ["run", "--model", str(model), "--experiment-id", "E1"]
    args += ["--experiments-dir", str(public), "--threads", "2"]
    args += ["--blind-suite", str(suite), "--seal-metadata", str(seal)]
    assert cli.main([*args, "--private-dir", str(private)]) == 0

    output = capsys.readouterr()
    published = [p for p in public.rglob("*") if p.is_file()]
    assert {p.name for p in published}.isdisjoint({"replies.jsonl", "review.csv"})
    texts = [p.read_text(encoding="utf-8") for p in published] + [output.out, output.err]
    assert not any("PREGUNTA-SECRETA" in text for text in texts)

    responses = json.loads((private / "E1_responses.json").read_text(encoding="utf-8"))
    assert set(responses) == {"42", "43", "44"}
    assert set(responses["42"]) == {"blind_0", "blind_1", "blind_2"}
    # El evaluador de la Fase 18 acepta el archivo y da el mismo resultado.
    official = evaluate_blind_suite_results(
        load_sealed_blind_suite(suite, seal_metadata_path=seal),
        {int(seed): replies for seed, replies in responses.items()},
    )
    result = json.loads((public / "E1" / "benchmark.json").read_text(encoding="utf-8"))
    assert result["version"] == "v1-blind"
    assert result["accuracy"]["overall"]["rate"] == round(official["pooled"]["rate"], 4)
    assert result["seal_verification"]["verified"] is True

    # No se pisa un resultado que ya existe.
    assert cli.main([*args, "--private-dir", str(private)]) == 2
    assert "ya tiene un resultado" in capsys.readouterr().err


def test_the_two_axes_run_separately(tmp_path: Path, cli: ModuleType) -> None:
    model = _checkpoint(tmp_path / "m", d_model=64, n_kv_heads=4, max_seq_len=256)
    texts = tmp_path / "texts"
    texts.mkdir()
    for name in ("test_es", "test_en"):
        line = json.dumps({"text": f"Texto de prueba para {name}."})
        (texts / f"{name}.jsonl").write_text(line, encoding="utf-8")
    args = ["run", "--model", str(model), "--experiments-dir", str(tmp_path / "e")]
    args += ["--threads", "2", "--kind", "base", "--limit", "1", "--text-dir", str(texts)]

    def run(axis: str) -> dict[str, Any]:
        assert cli.main([*args, "--experiment-id", axis, "--axis", axis]) == 0
        path = tmp_path / "e" / axis / "benchmark.json"
        return dict(json.loads(path.read_text(encoding="utf-8")))

    system = run("system")
    assert system["system"]["runs"][0]["tokens_per_sec"]["p50"] > 0
    assert system["likelihood"] is None
    assert not (tmp_path / "e" / "system" / "replies.jsonl").exists()
    quality = run("quality")
    assert quality["system"] is None
    assert set(quality["likelihood"]) == {"test_es", "test_en"}


def test_blind_run_refuses_a_private_folder_inside_the_repo(
    tmp_path: Path, cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    suite, seal = _blind_files(tmp_path)
    args = ["run", "--model", "x", "--experiment-id", "E", "--blind-suite", str(suite)]
    assert cli.main(args) == 2
    assert "van juntos" in capsys.readouterr().err
    inside = str(REPO_ROOT / "experiments")
    assert cli.main([*args, "--seal-metadata", str(seal), "--private-dir", inside]) == 2
    assert "fuera del repo" in capsys.readouterr().err


def test_cases_command_counts_new_files(
    tmp_path: Path, cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = tmp_path / "nuevos.yaml"
    items = [_item(f"n{i}", category="multi_turn") for i in range(30)]
    extra.write_text(yaml.safe_dump({"cases": items}, allow_unicode=True), encoding="utf-8")
    assert cli.main(["cases", "--config", str(CONFIG_PATH), "--extra", str(extra)]) == 0
    text = capsys.readouterr().out
    assert "50 de 50: cumple" in text
    assert "faltan 10" in text
