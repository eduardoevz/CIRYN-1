"""Pruebas sin red ni `data/` de `scripts/prepare_sft_v3_1.py` (Fase 20, Act. 20.2)."""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from typing import Any

import pytest

from ciryn.config import load_project_config
from ciryn.inference.chat_manager import format_rag_context_prompt
from ciryn.tokenizer import CIRYNTokenizer

pytest.importorskip("datasets")  # `prepare_sft_v3` lo importa y solo está en el extra `data`

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import prepare_sft_v3_1 as v31  # noqa: E402


def _record(
    rid: str, user: str, reply: str, *, category: str, source: str = "mlqa_es", lang: str = "es"
) -> dict[str, Any]:
    return {
        "id": rid,
        "source": source,
        "license": "CC BY-SA 3.0",
        "language": lang,
        "category": category,
        "messages": [
            {"role": "system", "content": "Eres CIRYN-1."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": reply},
        ],
    }


def _reading(rid: str, context: str, question: str, answer: str) -> dict[str, Any]:
    user = format_rag_context_prompt(question, context, language="es")
    return _record(rid, user, f"Según el contexto: {answer}", category="extractive_qa")


def _town(i: int) -> dict[str, Any]:
    fact = f"El molino de Villa{i:02d} se construyó con piedra gris del cerro."
    return _reading(f"t{i}", fact, f"¿Con qué se construyó el molino de Villa{i:02d}?", fact)


def test_open_assistant_only_in_oasst2_assistant_messages() -> None:
    def oasst(user: str, reply: str, source: str = "oasst2") -> bool:
        return v31.mentions_open_assistant(
            _record("x", user, reply, category="conv_general", source=source)
        )

    assert oasst("Hola", "Soy Open Assistant.") and oasst("Hola", "Soy OpenAssistant.")
    assert not oasst("¿Eres Open Assistant?", "No.")
    assert not oasst("Hola", "Soy Open Assistant.", source="dolly_15k")


def test_refusals_are_unified_except_open_ones() -> None:
    rows = [
        _record("a", "q", "Otra frase.", category="abstention_contextual"),
        _record("b", "q", "Another one.", category="abstention_multi", lang="en"),
        _record("c", "q", "Sin internet.", category="abstention_open"),
    ]
    v31.unify_refusals(rows)
    assert [r["messages"][-1]["content"] for r in rows] == [
        v31.REFUSALS["es"],
        v31.REFUSALS["en"],
        "Sin internet.",
    ]


def test_is_answerless_ignores_case_and_accents() -> None:
    question = v31.parse_reading(
        _reading("q", "La torre la levantó Ibarra.", "¿Quién la levantó?", "La levantó Ibarra.")
    )
    same_answer = v31.parse_reading(
        _reading("c", "Dicen que LA LEVANTO IBARRA hace un siglo.", "¿Qué dicen?", "Nada más.")
    )
    shared = "Su primer mercado se abrió junto al río principal."
    one = v31.parse_reading(_reading("d", f"{shared} Hoy ya no existe.", "¿Dónde?", "Hoy no."))
    two = v31.parse_reading(_reading("e", f"Era pequeño. {shared}", "¿Cómo?", "Era pequeño."))
    assert not v31.is_answerless(same_answer, question)
    assert not v31.is_answerless(one, two)
    assert v31.is_answerless(one, question)


def test_contrast_hard_takes_the_question_with_most_shared_words() -> None:
    river = _reading("r", "El puente del río Duero mide cien metros.", "¿Cuánto mide?", "Cien.")
    near = _reading("n", "Lo pintó Ana ayer.", "¿Quién pintó el puente del Duero?", "Lo pintó Ana.")
    far = _reading("f", "Comen hojas verdes.", "¿Qué comen las jirafas?", "Comen hojas verdes.")
    readings = [v31.parse_reading(r) for r in (river, far, near)]
    for seed in range(10):
        rows, kept = v31.build_contrast(readings, {"hard": 1}, set(), random.Random(seed))
        if kept == {"r"}:
            break
    context, question = v31.v3.split_rag_prompt(rows[0]["messages"][1]["content"])
    assert (context, question) == (
        "El puente del río Duero mide cien metros.",
        "¿Quién pintó el puente del Duero?",
    )
    assert rows[0]["messages"][-1]["content"] == v31.REFUSALS["es"]
    assert (rows[0]["contrast_type"], rows[0]["shared_words"]) == ("hard", 2)


def test_contrast_quotas_use_each_context_and_question_once() -> None:
    readings = [v31.parse_reading(_town(i)) for i in range(12)]
    rows, kept = v31.build_contrast(readings, {"hard": 4, "random": 4}, set(), random.Random(0))
    parts = [v31.v3.split_rag_prompt(r["messages"][1]["content"]) for r in rows]
    assert [r["contrast_type"] for r in rows] == ["hard"] * 4 + ["random"] * 4
    assert len({c for c, _ in parts}) == len({q for _, q in parts}) == len(kept) == 8
    assert all(q[-7:-1] not in c for c, q in parts)  # nunca su propia pregunta
    with pytest.raises(RuntimeError):
        v31.build_contrast(readings, {"random": 13}, set(), random.Random(0))


def test_excluded_pairs_are_replaced_without_moving_the_rest(tmp_path: Path) -> None:
    readings = [v31.parse_reading(_town(i)) for i in range(12)]
    quotas = {"hard": 3, "random": 3}
    before, kept = v31.build_contrast(readings, quotas, set(), random.Random(0))
    pair = before[1]["id"].removeprefix("abstention_contrast_").split("__")
    path = tmp_path / "excluidos.txt"
    path.write_text(f"# comentario\n{' '.join(pair)}\n", encoding="utf-8")
    excluded = v31.load_excluded_pairs(path)
    assert excluded == {tuple(pair)}
    after, kept_after = v31.build_contrast(readings, quotas, excluded, random.Random(0))
    assert kept_after == kept
    assert [a == b for a, b in zip(after, before, strict=True)] == [True, False] + [True] * 4
    assert len({v31.v3.split_rag_prompt(r["messages"][1]["content"])[1] for r in after}) == 6
    with pytest.raises(RuntimeError, match="desconocidos"):
        v31.build_train([_town(1)], 8, {("t1", "no_existe")}, random.Random(0))


def test_joined_examples_share_context_and_keep_question_and_answer() -> None:
    rows = [_town(i) for i in range(6)]
    originals = {r["id"]: r for r in rows}
    readings = [v31.parse_reading(r) for r in rows]
    joined = v31.join_contexts(readings, 4, random.Random(0))
    contexts: dict[str, list[str]] = {}
    for rid, row in joined.items():
        context, question = v31.v3.split_rag_prompt(row["messages"][1]["content"])
        own_context, own_question = v31.v3.split_rag_prompt(
            originals[rid]["messages"][1]["content"]
        )
        assert question == own_question and own_context in context.split("\n")
        assert row["messages"][-1] == originals[rid]["messages"][-1]
        contexts.setdefault(context, []).append(rid)
    assert len(joined) == 4 and [len(ids) for ids in contexts.values()] == [2, 2]
    with pytest.raises(RuntimeError):
        v31.join_contexts([readings[0], readings[0]], 2, random.Random(0))


def test_identity_cards_get_the_factor_from_yaml() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "base_50m.yaml",
            REPO_ROOT / "configs" / "sft" / "sft_base_50m_v3_1.yaml",
        ),
        resolve_root=REPO_ROOT,
    )
    assert cfg.sft is not None
    card = _record("i", "¿Quién eres?", "Soy CIRYN-1.", category="identity")
    other = _record("m", "Hola", "Hola.", category="multi_turn")
    rows = v31.repeat_identity([card, other, copy.deepcopy(card)], cfg.sft.identity_repeat_factor)
    assert [r["id"] for r in rows] == ["m"] + ["i"] * 8


def test_build_train_replaces_joined_and_keeps_contrast_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(v31, "CONTRAST", {"es": {"hard": 2, "random": 2}, "en": {}})
    monkeypatch.setattr(v31, "JOINED", {"es": 4, "en": 0})
    source = [_town(i) for i in range(10)]
    train = v31.build_train(copy.deepcopy(source), 8, set(), random.Random(3))
    assert train == v31.build_train(copy.deepcopy(source), 8, set(), random.Random(3))
    by_category = v31.Counter(r["category"] for r in train)
    assert by_category == {"extractive_qa": 6, "extractive_joined": 4, "abstention_contrast": 4}
    intact = {
        v31.v3.split_rag_prompt(r["messages"][1]["content"])[0]
        for r in train
        if r["category"] == "extractive_qa"
    }
    for row in train:
        if row["category"] == "abstention_contrast":
            assert v31.v3.split_rag_prompt(row["messages"][1]["content"])[0] in intact


def test_truncation_and_leaks_are_detected() -> None:
    tokenizer = CIRYNTokenizer.from_dir(REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1")
    row = _town(1)
    v31.recount_tokens([row], tokenizer, 1024)
    assert row["total_tokens"] > row["supervised_tokens"] > 0
    with pytest.raises(RuntimeError, match="truncado"):
        v31.recount_tokens([row], tokenizer, 20)
    assert not any(v31.find_leaks([_town(1)], [_town(2)]).values())
    assert all(v31.find_leaks([_town(1)], [_town(1)]).values())


def test_remove_rows_keeps_the_rest_and_rejects_bad_ids(tmp_path: Path) -> None:
    rows = [_town(i) for i in (1, 2, 3, 3)]
    path = tmp_path / "filas.txt"
    path.write_text("# comentario\nt2\n", encoding="utf-8")
    assert v31.remove_rows(rows, path) == [rows[0], rows[2], rows[3]]
    for bad in ("t3", "no_existe"):  # repetido y desconocido
        path.write_text(f"{bad}\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match=bad):
            v31.remove_rows(rows, path)


def test_shared_text_is_found_outside_local_context() -> None:
    text = "En este torneo fue el capitán de Brasil, jugó seis partidos y anotó un gol"
    val = [_reading("v", f"{text}.", "¿Quién fue el capitán?", "No importa.")]
    plain = _record("p", f"Resume: «{text.upper()}»", "Fue capitán.", category="conv_general")
    short = _record("s", " ".join(text.split()[:12]), "Sí.", category="conv_general")
    in_reply = _record("r", "Hola", text, category="conv_general")
    assert v31.rows_sharing_text([plain, short, in_reply], val) == ["p"]


def test_counts_hide_source_and_category() -> None:
    assert v31.counts([_town(1)]) == {"examples": 1, "by_language": {"es": 1}}
