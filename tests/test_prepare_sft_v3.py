"""Pruebas sin red de `scripts/prepare_sft_v3.py` (Fase 20, Act. 20.2)."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from ciryn.config import load_project_config
from ciryn.evaluation import compute_file_sha256, load_sealed_blind_suite
from ciryn.evaluation.factual_eval import normalize_eval_text
from ciryn.inference.chat_manager import format_rag_context_prompt
from ciryn.tokenizer import CIRYNTokenizer

pytest.importorskip("datasets")  # solo está en el extra `data`

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))  # el script importa `prepare_sft_v2`
_spec = importlib.util.spec_from_file_location(
    "prepare_sft_v3", REPO_ROOT / "scripts" / "prepare_sft_v3.py"
)
assert _spec is not None and _spec.loader is not None
v3 = importlib.util.module_from_spec(_spec)
sys.modules["prepare_sft_v3"] = v3
_spec.loader.exec_module(v3)

CONTEXT = (
    "La ciudad de Arvalo fue fundada por colonos del norte en una llanura fértil. "
    "Su primer mercado se abrió junto al río principal de la comarca. "
    "La torre del reloj fue construida en 1742 por el maestro Ibarra. "
    "Durante el siglo siguiente la población creció de forma muy rápida. "
    "Hoy la economía depende sobre todo de la agricultura y del turismo."
)


@pytest.fixture(scope="module")
def tokenizer() -> CIRYNTokenizer:
    return CIRYNTokenizer.from_dir(REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1")


def _chat(
    user: str, reply: str, *, source: str = "aya_dataset", turns: int = 1, lang: str = "es"
) -> dict[str, Any]:
    messages = []
    for turn in range(turns):
        messages.append({"role": "user", "content": f"{user} {turn}"})
        messages.append({"role": "assistant", "content": reply})
    return {"source": source, "language": lang, "messages": messages}


def test_split_sentences_keeps_abbreviations_and_initials() -> None:
    text = "El Dr. García vive en St. Louis desde 1990. Trabaja con J. Pérez en el museo."
    spans = v3.split_sentences(text)
    assert [text[a:b] for a, b in spans] == [
        "El Dr. García vive en St. Louis desde 1990.",
        "Trabaja con J. Pérez en el museo.",
    ]


@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_pick_window_places_target(position: str) -> None:
    rng = random.Random(0)
    sizes = set()
    for _ in range(200):
        window = v3.pick_window(10, 5, position, rng)
        assert window is not None
        start, end = window
        size, offset = end - start, 5 - start
        assert 2 <= size <= 6 and 0 <= start and end <= 10
        sizes.add(size)
        assert {"start": offset == 0, "end": offset == size - 1, "middle": 0 < offset < size - 1}[
            position
        ]
    assert len(sizes) > 1
    assert v3.pick_window(2, 0, "middle", rng) is None


def test_reading_record_and_unanswerable(tokenizer: CIRYNTokenizer) -> None:
    answerable = v3.QA(
        "q1", "¿En qué año se construyó la torre?", "1742", CONTEXT.index("1742")
    )
    unanswerable = v3.QA("q2", "¿Cuántos puentes tiene la ciudad?", None, -1)
    passage = v3.Passage("squad_es_v2", CONTEXT, (answerable, unanswerable))
    common = {
        "index": 0,
        "rng": random.Random(1),
        "tokenizer": tokenizer,
        "system_prompts": {"es": "Eres CIRYN-1.", "en": "You are CIRYN-1."},
        "max_seq_len": 1024,
    }
    record = v3.build_reading_record(passage, answerable, position="middle", **common)
    assert record is not None
    context, question = v3.split_rag_prompt(record["messages"][1]["content"])
    assert question == answerable.question
    assert record["messages"][2]["content"] == (
        "Según el contexto: La torre del reloj fue construida en 1742 por el maestro Ibarra."
    )
    sentences = [context[a:b] for a, b in v3.split_sentences(context)]
    assert 3 <= record["sentences"] == len(sentences) <= 6
    assert "1742" not in sentences[0] and "1742" not in sentences[-1]

    refusal = v3.build_reading_record(passage, unanswerable, position=None, **common)
    assert refusal is not None
    assert refusal["category"] == "abstention_multi"
    assert refusal["messages"][2]["content"] in v3.v2.ES_UNANS_TEMPLATES


def test_val_passage_blocks_the_same_passage_in_the_other_language() -> None:
    english = "The clock tower was built in 1742 by the master builder Ibarra."
    passages = {
        "xquad_es": [v3.Passage("xquad_es", CONTEXT, (v3.QA("a", "q", "x", 0),))],
        "xquad_en": [v3.Passage("xquad_en", english, (v3.QA("a", "q", "x", 0),))],
        "mlqa_es": [v3.Passage("mlqa_es", "Otro pasaje sin relación.", (v3.QA("b", "q", "x", 0),))],
    }
    keys = v3.keys_of_passages(passages, {"a"})
    assert v3.context_keys(english) <= keys and v3.context_keys(CONTEXT) <= keys
    assert not v3.context_keys("Otro pasaje sin relación.") & keys


def test_select_reading_balances_positions_and_fails_when_short() -> None:
    passages = [
        v3.Passage("mlqa_es", f"p{i}", tuple(v3.QA(f"{i}-{j}", "q", "a", 0) for j in range(5)))
        for i in range(4)
    ]

    def build(passage: Any, qa: Any, position: str | None, index: int) -> dict[str, Any]:
        return {"passage": passage.context, "position": position}

    rows = v3.select_reading(
        passages, quota=9, answerable=True, build=build, accept=lambda p, r: True
    )
    assert [r["position"] for r in rows] == ["start", "middle", "end"] * 3
    assert max(sum(r["passage"] == f"p{i}" for r in rows) for i in range(4)) == 3
    with pytest.raises(RuntimeError):
        v3.select_reading(
            passages, quota=13, answerable=True, build=build, accept=lambda p, r: True
        )


def test_conversations_multi_turn_first_and_token_limits(tokenizer: CIRYNTokenizer) -> None:
    medium = "palabra " * 110  # entre 97 y 128 tokens
    assert 96 < len(tokenizer.encode(medium)) <= 128
    rows = [
        _chat("único corto", "Sí."),
        _chat("único medio", medium),
        _chat("multi oasst", medium, source="oasst2", turns=2),
        _chat("multi ajeno", "Sí.", turns=2),
        _chat("identidad", "Sí.", source="ciryn_identity_curated"),
        _chat("repetido", "Sí."),
        _chat("repetido", "Sí."),
    ]
    chosen = v3.select_conversations(
        rows,
        tokenizer,
        targets={"es": 3},
        accept=lambda r: True,
        rng=random.Random(0),
        max_seq_len=1024,
    )
    assert chosen[0]["category"] == "conv_multi_turn"
    assert sorted(r["messages"][0]["content"] for r in chosen[1:]) == [
        "repetido 0",
        "único corto 0",
    ]
    with pytest.raises(RuntimeError):
        v3.select_conversations(
            rows,
            tokenizer,
            targets={"es": 4},
            accept=lambda r: True,
            rng=random.Random(0),
            max_seq_len=1024,
        )


def test_identity_from_yaml_and_cap_for_memory() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(
            REPO_ROOT / "configs" / "model" / "base_50m.yaml",
            REPO_ROOT / "configs" / "sft" / "sft_base_50m_v3.yaml",
        ),
        resolve_root=REPO_ROOT,
    )
    assert cfg.sft is not None and cfg.model is not None
    assert cfg.sft.seq_len == cfg.model.max_seq_len == 1024
    assert cfg.sft.identity_repeat_factor == 3
    assert v3.curated_repeats("identity", cfg.sft.identity_repeat_factor) == 3
    assert v3.curated_repeats("identity", 5) == 5
    assert v3.curated_repeats("multi_turn", 3) <= 4
    assert v3.curated_repeats("context_memory", 3) == 4

    identity = [{"category": "identity", "language": "es", "messages": []}]
    assert len(v3.build_curated(identity, [], [], cfg.sft.identity_repeat_factor)) == 3


def test_is_blocked_checks_question_context_and_ngrams() -> None:
    context = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce"
    record = {
        "messages": [
            {
                "role": "user",
                "content": format_rag_context_prompt("¿Qué número sigue?", context, language="es"),
            }
        ]
    }
    assert not v3.is_blocked(record, set(), set())
    assert v3.is_blocked(record, {normalize_eval_text("¿Qué número sigue?")}, set())
    assert v3.is_blocked(record, {normalize_eval_text(context)}, set())
    assert v3.is_blocked(record, set(), v3.v2._word_ngrams(context, n=13, stride=1))


def _messages(*pairs: tuple[str, str]) -> dict[str, Any]:
    return {"messages": [{"role": role, "content": content} for role, content in pairs]}


def _fake_index(tmp_path: Path) -> tuple[set[str], set[tuple[str, ...]]]:
    """Suite inventada, cargada con su propio sello."""
    suite = tmp_path / "suite_falsa.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "items": [
                    {
                        "id": "falsa-1",
                        "category": "lectura",
                        "question": "¿Quién pintó el faro de Zarnia?",
                        "context": "El faro azul de Zarnia fue pintado por tres hermanas "
                        "durante un verano muy largo.",
                        "expected_answers": ["las hermanas"],
                    },
                    {"id": "falsa-2", "turns": [{"role": "user", "content": "¿Y el de Oriel?"}]},
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    seal = tmp_path / "sello.yaml"
    seal.write_text(
        yaml.safe_dump({"sha256": compute_file_sha256(suite), "item_count": 2}), encoding="utf-8"
    )
    index: tuple[set[str], set[tuple[str, ...]]] = v3.build_blind_index(
        load_sealed_blind_suite(suite, seal_metadata_path=seal)
    )
    return index


def test_match_key_ignores_case_accents_and_punctuation() -> None:
    assert v3.match_key("¿Quién, PINTÓ el faro?\u200b") == "quien pinto el faro"


def test_blind_suite_matches_questions_turns_and_eight_words(tmp_path: Path) -> None:
    index = _fake_index(tmp_path)
    rag = format_rag_context_prompt("quien pinto el faro de zarnia", "Otro texto.", language="es")
    assert v3.matches_blind(_messages(("user", rag)), *index)
    assert v3.matches_blind(_messages(("user", "Y el de Oriel")), *index)
    eight = "Sí: el faro azul de Zarnia fue pintado por alguien."
    assert v3.matches_blind(_messages(("user", "Otra cosa"), ("assistant", eight)), *index)

    seven = "el faro azul de Zarnia fue pintado"
    assert not v3.matches_blind(_messages(("assistant", seven)), *index)
    assert not v3.matches_blind(_messages(("system", eight), ("user", "Hola")), *index)
    # Una respuesta esperada corta no convierte en coincidencia un turno de usuario.
    assert not v3.matches_blind(_messages(("user", "las hermanas")), *index)


def test_user_keys_find_the_same_question_across_formats() -> None:
    rag = format_rag_context_prompt("¿Cuál es el río?", "Un pasaje.", language="es")
    assert v3.user_keys(_messages(("user", rag))) & v3.user_keys(
        _messages(("user", "cual es el rio"))
    )


def test_never_reads_forbidden_or_blind_sources() -> None:
    source = (REPO_ROOT / "scripts" / "prepare_sft_v3.py").read_text(encoding="utf-8")
    assert "ciryn_world_reference" not in source
    assert "CIRYN-Eval-Blind-v1.yaml" not in source  # la ruta de la suite solo llega por opción


def test_pretrain_overlap_needs_thirteen_words_and_all_files(
    tmp_path: Path, tokenizer: CIRYNTokenizer
) -> None:
    words = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece"
    eos = tokenizer.eos_id
    ids = tokenizer.encode(f"Antes: {words} y después.") + [eos] + tokenizer.encode("Otro texto.")
    for split in v3.PRETRAIN_SPLITS[:-1]:
        np.array(ids, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    with pytest.raises(FileNotFoundError, match="test_en.bin"):
        v3.pretrain_texts(tmp_path, tokenizer)
    np.array(ids, dtype=np.uint16).tofile(tmp_path / "test_en.bin")

    records = [
        _messages(("user", "Hola"), ("assistant", words.upper())),
        _messages(("user", words.rsplit(" ", 1)[0])),
        _messages(("system", words), ("user", "Hola")),
    ]
    documents = v3.pretrain_texts(tmp_path, tokenizer)
    assert v3.pretrain_overlaps(records, documents) == [True, False, False]


def test_identity_replies_are_replaced_and_required() -> None:
    old = "Soy CIRYN-1 Small, de 10.6 millones."
    records = [_messages(("user", q), ("assistant", old)) for q in v3.IDENTITY_REPLIES]
    assert v3.stale_identity(records) == 2
    v3.update_identity(records)
    assert [r["messages"][1]["content"] for r in records] == list(v3.IDENTITY_REPLIES.values())
    assert v3.stale_identity(records) == 0
    with pytest.raises(RuntimeError):
        v3.update_identity(records[:1])


def test_squad_es_skips_questions_without_answers_not_marked_impossible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qas = [
        {"id": "rota", "question": "q1", "is_impossible": False, "answers": []},
        {"id": "imposible", "question": "q2", "is_impossible": True, "answers": []},
    ]

    def fake(path: str, name: str | None = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"paragraphs": [{"context": CONTEXT, "qas": qas}]}] if "squad-es" in path else []

    monkeypatch.setattr(v3, "pinned_load_dataset", fake)
    (passage,) = v3.load_passages()["squad_es_v2"]
    assert [qa.qid for qa in passage.qas] == ["imposible"]


def test_heldout_question_repeats_are_detected_by_user_message() -> None:
    keys = v3.user_keys(_messages(("user", "¿Cómo se llama el faro de Zarnia?")))
    rag = format_rag_context_prompt("Como se llama el faro de Zarnia", "Un texto.", language="es")
    train = [
        _messages(("user", "como se llama EL FARO de zarnia"), ("assistant", "Otra respuesta.")),
        _messages(("user", "Hola"), ("user", "¿Cómo se llama el faro de Zarnia?")),
        _messages(("user", rag)),
        _messages(("user", "¿Cómo se llama el faro de Oriel?"), ("assistant", "Se llama Ino.")),
        _messages(("user", "Hola"), ("assistant", "¿Cómo se llama el faro de Zarnia?")),
    ]
    assert [not keys.isdisjoint(v3.user_keys(r)) for r in train] == [True, True, True, False, False]
