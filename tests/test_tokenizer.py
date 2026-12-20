"""Pruebas unitarias e integración del tokenizador propio CIRYN-Tok-v1 (Fase 02)."""

from __future__ import annotations

import json
import shutil
import unicodedata
from pathlib import Path

import pytest

from ciryn.config import load_project_config
from ciryn.tokenizer import (
    CIRYNTokenizer,
    build_multilingual_roundtrip_suite,
    evaluate_tokenizer,
    normalize_document,
    save_tokenizer_artifacts,
    train_bpe_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_CFG_PATH = REPO_ROOT / "configs" / "tokenizer" / "bpe_16k_es_en.yaml"
FROZEN_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"


def _load_tok_cfg() -> tuple[object, object]:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(TOKENIZER_CFG_PATH,),
        env={},
    )
    assert cfg.tokenizer is not None
    return cfg, cfg.tokenizer


def test_tokenizer_config_loads_and_validates() -> None:
    _, tok_cfg = _load_tok_cfg()
    assert tok_cfg.vocab_size == 16384  # type: ignore[attr-defined]
    assert len(tok_cfg.special_tokens) == 16  # type: ignore[attr-defined]
    assert tok_cfg.special_tokens[0] == "<|pad|>"  # type: ignore[attr-defined]
    assert tok_cfg.special_tokens[4] == "<|im_end|>"  # type: ignore[attr-defined]


def test_normalize_document_nfc_and_bounds() -> None:
    nfd = unicodedata.normalize("NFD", "canción pingüino\r\nmañana\x00")
    out = normalize_document(nfd, max_doc_chars=100)
    assert "\r" not in out
    assert "\x00" not in out
    assert out == unicodedata.normalize("NFC", "canción pingüino\nmañana")


def test_micro_bpe_training_roundtrip_chat_and_checksum(tmp_path: Path) -> None:
    _, tok_cfg = _load_tok_cfg()
    suite = build_multilingual_roundtrip_suite()
    corpus = suite * 4

    tok = train_bpe_tokenizer(
        corpus,
        tok_cfg,  # type: ignore[arg-type]
        vocab_size_override=1024,
        min_frequency_override=2,
    )
    assert tok.get_vocab_size() <= 1024
    assert tok.get_vocab_size() >= 272  # 16 specials + 256 bytes

    save_tokenizer_artifacts(
        tok,
        tok_cfg,  # type: ignore[arg-type]
        tmp_path,
        metadata={"experiment_id": "TEST-MICRO"},
    )
    wrapper = CIRYNTokenizer.from_dir(tmp_path, verify_checksum=True)

    # Verificar IDs especiales exactos 0..15
    assert wrapper.pad_id == 0
    assert wrapper.bos_id == 1
    assert wrapper.eos_id == 2
    assert wrapper.im_start_id == 3
    assert wrapper.im_end_id == 4
    assert wrapper.system_id == 5
    assert wrapper.user_id == 6
    assert wrapper.assistant_id == 7

    # Verificar round-trip 100% lossless en toda la suite (>200 casos)
    eval_res = evaluate_tokenizer(
        wrapper.raw,
        suite[:50],
        suite[50:100],
        tok_cfg.special_tokens,  # type: ignore[attr-defined]
    )
    assert eval_res["roundtrip_suite"]["total_cases"] >= 200
    assert eval_res["roundtrip_suite"]["exact_match_pct"] == 100.0
    assert eval_res["roundtrip_suite"]["unk_count"] == 0
    assert eval_res["special_tokens_atomic"] is True

    # Verificar formato ChatML y codificación atómica de marcadores de rol
    formatted = wrapper.format_chat(
        [
            {"role": "system", "content": "Eres CIRYN-1."},
            {"role": "user", "content": "¿Cuál es tu nombre?"},
        ],
        add_generation_prompt=True,
    )
    ids = wrapper.encode(formatted)
    assert ids[0] == wrapper.im_start_id
    assert ids[1] == wrapper.system_id
    assert wrapper.im_end_id in ids
    assert ids[-2:] == [wrapper.assistant_id, wrapper.encode("\n")[0]]

    # Verificar detección de corrupción SHA-256
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(tok_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupción detectada"):
        CIRYNTokenizer.from_dir(tmp_path, verify_checksum=True)


def test_frozen_ciryn_tok_v1_artifact_meets_phase_02_contract() -> None:
    if not (FROZEN_ARTIFACT_DIR / "tokenizer.json").exists():
        pytest.skip("Artefacto congelado CIRYN-Tok-v1 aún no generado.")

    _, tok_cfg = _load_tok_cfg()
    wrapper = CIRYNTokenizer.from_dir(FROZEN_ARTIFACT_DIR, verify_checksum=True)

    # Contrato de vocabulario y compatibilidad np.uint16
    assert wrapper.vocab_size == 16384
    for expected_id, tok in enumerate(tok_cfg.special_tokens):  # type: ignore[attr-defined]
        assert wrapper.encode(tok) == [expected_id]

    # Suite multilingüe >200 casos 100% lossless y rangos uint16
    suite = build_multilingual_roundtrip_suite()
    encoded_batch = wrapper.encode_batch(suite)
    for sample, ids in zip(suite, encoded_batch, strict=True):
        assert all(0 <= tid <= 65535 for tid in ids)
        assert wrapper.decode(ids) == unicodedata.normalize("NFC", sample)

    # Verificar métricas registradas en tokenizer_meta.json
    meta = json.loads((FROZEN_ARTIFACT_DIR / "tokenizer_meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] == 16384
    assert meta["eval_metrics"]["roundtrip_suite"]["exact_match_pct"] == 100.0
    assert meta["eval_metrics"]["special_tokens_atomic"] is True
    assert meta["eval_metrics"]["fertility_ratio_es_en"] <= tok_cfg.max_fertility_ratio_es_en  # type: ignore[attr-defined]


def test_text_checksum_is_independent_of_line_endings_but_detects_corruption(
    tmp_path: Path,
) -> None:
    """L1 (Fase 16): LF/CRLF no afecta a texto; binarios y corrupción real siguen detectados."""
    import hashlib

    from ciryn.utils.integrity import verify_file_sha256

    lf = b'{\n  "a": 1,\n  "b": [1, 2]\n}\n'
    crlf = lf.replace(b"\n", b"\r\n")
    for suffix in (".json", ".md", ".yaml"):
        path = tmp_path / f"f{suffix}"
        for written in (lf, crlf):
            path.write_bytes(written)
            for recorded in (lf, crlf):  # hash registrado en LF o CRLF
                assert verify_file_sha256(path, hashlib.sha256(recorded).hexdigest())
        path.write_bytes(lf.replace(b"1", b"2", 1))  # corrupción real
        assert not verify_file_sha256(path, hashlib.sha256(lf).hexdigest())
        assert not verify_file_sha256(path, hashlib.sha256(crlf).hexdigest())

    binary = tmp_path / "model.safetensors"  # binario: sin normalización
    binary.write_bytes(b"ab\r\ncd\n")
    assert verify_file_sha256(binary, hashlib.sha256(b"ab\r\ncd\n").hexdigest())
    assert not verify_file_sha256(binary, hashlib.sha256(b"ab\ncd\n").hexdigest())

    # Wrapper: checksum registrado en CRLF + archivo en LF => carga; byte alterado => falla
    shutil.copytree(FROZEN_ARTIFACT_DIR, tmp_path / "tok")
    CIRYNTokenizer.from_dir(tmp_path / "tok", verify_checksum=True)
    meta = tmp_path / "tok" / "tokenizer_meta.json"
    meta.write_bytes(meta.read_bytes().replace(b"42", b"43", 1))
    with pytest.raises(ValueError, match="Corrupción detectada"):
        CIRYNTokenizer.from_dir(tmp_path / "tok", verify_checksum=True)


def test_saved_tokenizer_artifacts_use_lf(tmp_path: Path) -> None:
    """Los JSON del tokenizador se escriben en LF en cualquier sistema operativo (ADR-010)."""
    from ciryn.tokenizer.trainer import _atomic_write_text

    target = tmp_path / "tokenizer_meta.json"
    _atomic_write_text(target, '{\n  "a": 1\n}')
    assert target.read_bytes() == b'{\n  "a": 1\n}'
