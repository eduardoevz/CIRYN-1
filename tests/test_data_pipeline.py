"""Pruebas unitarias e integración del pipeline de datos Fase 03 (fixtures sintéticos)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ciryn.config import (
    DataDedupConfig,
    DataPipelineConfig,
    DataQualityConfig,
    DataSourceConfig,
    load_project_config,
)
from ciryn.data import (
    DocumentDeduplicator,
    clean_and_split_document,
    filter_and_mask_pii,
    luhn_check,
    mask_pii,
    matches_language,
    pack_tokenized_dataset,
    process_raw_to_clean,
)
from ciryn.data.pii import PiiPolicy
from ciryn.tokenizer import CIRYNTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CFG_PATH = REPO_ROOT / "configs" / "data" / "pretrain_v1.yaml"
TOKENIZER_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"
DATASET_V1_META = REPO_ROOT / "data" / "tokenized" / "v1" / "meta.json"


def needs_data(*modules: str) -> pytest.MarkDecorator:
    """Salta la prueba si falta algún paquete del extra opcional `data`."""
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason="requiere extra `data`")


def test_pretrain_v1_config_loads_and_balances_es_en() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(DATA_CFG_PATH,),
        env={},
    )
    assert cfg.data_pipeline is not None
    dp = cfg.data_pipeline
    assert len(dp.sources) == 5
    es_mb = sum(s.clean_target_mb for s in dp.sources if s.language == "es")
    en_mb = sum(s.clean_target_mb for s in dp.sources if s.language == "en")
    es_pct = 100.0 * es_mb / (es_mb + en_mb)
    assert 53.0 <= es_pct <= 58.0


def test_cleaning_nfc_html_and_ocr_rejection() -> None:
    q_cfg = DataQualityConfig(min_chars=80)
    nfd = unicodedata.normalize(
        "NFD",
        "<p>La educación científica en España impulsa la investigación "
        "en modelos de lenguaje propios y reproducibles durante décadas "
        "de desarrollo tecnológico.</p><script>alert(1)</script>",
    )
    chunks, reason = clean_and_split_document(nfd, q_cfg)
    assert reason is None
    assert len(chunks) == 1
    assert "<p>" not in chunks[0]
    assert "alert(1)" not in chunks[0]
    assert chunks[0] == unicodedata.normalize("NFC", chunks[0])

    # Regresión INC-009: separadores Unicode \u2028/\u2029 deben normalizarse a \n
    u_sep = (
        "Primera oración completa con separador Unicode especial.\u2028Segunda oración larga en "
        "español moderno para validar limpieza estable y determinista.\u2029Tercera oración final "
        "verificando que los registros JSONL permanecen completamente íntegros."
    )
    u_chunks, u_reason = clean_and_split_document(u_sep, q_cfg)
    assert u_reason is None
    assert len(u_chunks) == 1
    assert "\u2028" not in u_chunks[0]
    assert "\u2029" not in u_chunks[0]

    # Rechazo de ruido OCR / símbolos excesivos
    noisy_ocr = "§§§ ¤¤¤ ### ||| ^^^ ~~~ @@@ " * 15
    bad_chunks, bad_reason = clean_and_split_document(noisy_ocr, q_cfg)
    assert bad_chunks == []
    assert bad_reason in ("low_alpha", "high_symbol", "bad_word_len")


@needs_data("fast_langdetect")
def test_language_filter_es_and_en() -> None:
    es = (
        "El aprendizaje profundo permite entrenar redes neuronales autorregresivas "
        "capaces de modelar texto en español con gran precisión gramatical."
    )
    en = (
        "Deep learning enables training autoregressive neural networks "
        "that model natural language text in English with strong grammatical coherence."
    )
    assert matches_language(es, "es", threshold=0.75) is True
    assert matches_language(es, "en", threshold=0.75) is False
    assert matches_language(en, "en", threshold=0.75) is True
    assert matches_language(en, "es", threshold=0.75) is False


def test_pii_masking_luhn_and_density_discard() -> None:
    assert luhn_check("4532015112830366") is True
    assert luhn_check("4532015112830367") is False

    text = (
        "Contacto: juan.perez@ejemplo.org desde 192.168.1.45, "
        "teléfono +34 612 345 678, tarjeta 4532-0151-1283-0366. "
        "Periodo histórico 1810-1821 intacto."
    )
    masked, counts = filter_and_mask_pii(text, max_matches=5)
    assert masked is not None
    assert "<EMAIL>" in masked
    assert "<IP>" in masked
    assert "<PHONE>" in masked
    assert "<CARD>" in masked
    assert "1810-1821" in masked
    assert counts == {"email": 1, "ip": 1, "card": 1, "phone": 1}

    # Descarte por densidad > 5
    spam_pii = " ".join(f"user{i}@mail.com" for i in range(7))
    discarded, spam_counts = filter_and_mask_pii(spam_pii, max_matches=5)
    assert discarded is None
    assert spam_counts["email"] == 7


PII_POLICIES: tuple[PiiPolicy, ...] = ("strict", "web", "curated")


def _counts(email: int = 0, ip: int = 0, card: int = 0, phone: int = 0) -> dict[str, int]:
    return {"email": email, "ip": ip, "card": card, "phone": phone}


@pytest.mark.parametrize("policy", PII_POLICIES)
@pytest.mark.parametrize(
    ("text", "expected", "counts"),
    [
        ("Escribe a ana.ruiz@correo.es hoy", "Escribe a <EMAIL> hoy", _counts(email=1)),
        ("El host 8.8.8.8 respondió", "El host <IP> respondió", _counts(ip=1)),
        ("Router en 192.168.1.45.", "Router en <IP>.", _counts(ip=1)),
        ("Visa: 4222222222222.", "Visa: <CARD>.", _counts(card=1)),
        ("Mastercard 5555-5555-5555-4444.", "Mastercard <CARD>.", _counts(card=1)),
        ("Mastercard 2223003122003222.", "Mastercard <CARD>.", _counts(card=1)),
        ("Tarjeta 4532 0151 1283 0366 12/27", "Tarjeta <CARD> 12/27", _counts(card=1)),
        ("Visa 4532 0151 1283 0366 12/2027.", "Visa <CARD> 12/2027.", _counts(card=1)),
        ("Card 4532015112830366 05 / 27", "Card <CARD> 05 / 27", _counts(card=1)),
        ("Card 4532-0151-1283-0366 1/27", "Card <CARD> 1/27", _counts(card=1)),
        ("Amex 3782 822463 10005 09/28", "Amex <CARD> 09/28", _counts(card=1)),
        ("Visa 4532 0151 1283 0366 123", "Visa <CARD> 123", _counts(card=1)),
        ("Visa 4532-0151-1283-0366 123.", "Visa <CARD> 123.", _counts(card=1)),
        ("Card 4532015112830366 123", "Card <CARD> 123", _counts(card=1)),
        ("Amex 3782 822463 10005 1234", "Amex <CARD> 1234", _counts(card=1)),
        ("Visa 4222222222222 2027", "Visa <CARD> 2027", _counts(card=1)),
        ("Visa 4532 0151 1283 0366 123 12/27", "Visa <CARD> 123 12/27", _counts(card=1)),
        ("Visa 4532 0151 1283 0366 12/27 123", "Visa <CARD> 12/27 123", _counts(card=1)),
        ("Llámame: +34 612 345 678.", "Llámame: <PHONE>.", _counts(phone=1)),
        ("Phone: (555) 123-4567 now", "Phone: <PHONE> now", _counts(phone=1)),
        ("612-345-6789 (WhatsApp)", "<PHONE> (WhatsApp)", _counts(phone=1)),
    ],
)
def test_pii_true_positives_in_every_policy(
    policy: PiiPolicy, text: str, expected: str, counts: dict[str, int]
) -> None:
    assert filter_and_mask_pii(text, policy=policy) == (expected, counts)


@pytest.mark.parametrize(
    ("strict_text", "validated_text"),
    [
        ("Tarjeta <CARD>activa", "Tarjeta <CARD> activa"),
        ("Amex <CARD>vence", "Amex <CARD> vence"),
        ("Pago con <CARD>hoy", "Pago con <CARD> hoy"),
    ],
)
def test_pii_strict_keeps_original_separator_handling(
    strict_text: str, validated_text: str
) -> None:
    numbers = {
        "Tarjeta": "4532015112830366",
        "Amex": "3782 822463 10005",
        "Pago": "6011111111111117",
    }
    text = validated_text.replace("<CARD>", numbers[validated_text.split()[0]])
    assert mask_pii(text, policy="strict") == (strict_text, _counts(card=1))
    for policy in ("web", "curated"):
        assert mask_pii(text, policy=policy) == (validated_text, _counts(card=1))


@pytest.mark.parametrize("policy", ("web", "curated"))
@pytest.mark.parametrize(
    "text",
    [
        "ISBN 978-987-1234-56-7 rústica",
        "ISBN-13: 978-987-1234-56-7",
        "Código 978-987-1234-56-7 del lomo",
        "isbn: 979-101-2345-67-8",
        "ISBN 9780306406164 en la biblioteca",  # ISBN-13 válido que pasa Luhn, sin IIN de tarjeta
        "Pedido 1234567812345670 enviado",  # pasa Luhn, sin IIN de tarjeta
        "Tarjeta 4532015112830367 rechazada",  # IIN válido, falla Luhn
        "Visa 411111111111116 no existe",  # pasa Luhn, longitud inválida para Visa
        "Instala v2.4.1.0 ahora",
    ],
)
def test_pii_false_positives_in_web_and_curated(policy: PiiPolicy, text: str) -> None:
    assert filter_and_mask_pii(text, policy=policy) == (text, _counts())


def test_pii_false_positive_fixtures_pass_luhn() -> None:
    for digits in ("9780306406164", "1234567812345670", "411111111111116"):
        assert luhn_check(digits) is True
    weighted = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate("9780306406164"))
    assert weighted % 10 == 0  # además es un ISBN-13 válido


@pytest.mark.parametrize(
    "text",
    [
        "Escucha en 127.0.0.1 siempre",
        "Escucha en 127.10.20.30 siempre",
        "Enlaza a 0.0.0.0 para todo",
        "Ejemplo 192.0.2.10 de la RFC",
        "Ejemplo 198.51.100.7 de la RFC",
        "Ejemplo 203.0.113.99 de la RFC",
        "version 2.4.1.0 estable",
        "Versión: 10.0.0.1 estable",
        "Release 5.1.2.3 publicada",
        "driver v 6.3.96.1 instalado",
        "Apartado 1.2.3.4.5 del manual",
    ],
)
def test_pii_ip_versions_and_reserved_only_masked_in_strict(text: str) -> None:
    for policy in ("web", "curated"):
        assert filter_and_mask_pii(text, policy=policy) == (text, _counts())
    masked, counts = filter_and_mask_pii(text, policy="strict")
    assert masked is not None
    assert counts["ip"] >= 1
    assert masked.count("<IP>") == counts["ip"]


@pytest.mark.parametrize(
    ("text", "masked", "counts"),
    [
        ("Serie del equipo: 4532015112830366.", "Serie del equipo: <CARD>.", _counts(card=1)),
        ("Referencia 612-345-6789 del acta", "Referencia <PHONE> del acta", _counts(phone=1)),
        ("Usa admin@example.com aquí", "Usa <EMAIL> aquí", _counts(email=1)),
        ("Usa a@mail.example.org aquí", "Usa <EMAIL> aquí", _counts(email=1)),
    ],
)
def test_pii_curated_keeps_what_strict_and_web_mask(
    text: str, masked: str, counts: dict[str, int]
) -> None:
    assert filter_and_mask_pii(text, policy="curated") == (text, _counts())
    assert filter_and_mask_pii(text, policy="strict") == (masked, counts)
    assert filter_and_mask_pii(text, policy="web") == (masked, counts)


@pytest.mark.parametrize(
    ("text", "masked", "counts"),
    [
        ("Usa admin@example.com en 127.0.0.1", "Usa <EMAIL> en <IP>", _counts(email=1, ip=1)),
        ("ISBN 978-987-1234-56-7", "ISBN <PHONE>-56-7", _counts(phone=1)),
        ("ISBN 9780306406164 aquí", "ISBN <CARD>aquí", _counts(card=1)),
        ("Pedido 1234567812345670.", "Pedido <CARD>.", _counts(card=1)),
    ],
)
def test_pii_default_policy_is_strict(text: str, masked: str, counts: dict[str, int]) -> None:
    assert mask_pii(text) == (masked, counts)
    assert filter_and_mask_pii(text) == (masked, counts)


@pytest.mark.parametrize("policy", PII_POLICIES)
@pytest.mark.parametrize(
    "text",
    [
        "Serie 1234 5678 1234 5670 123",  # Luhn sin IIN de tarjeta
        "Visa 4532 0151 1283 0367 123",  # falla Luhn
        "Visa 45 32015112830366 123",  # agrupación que no es de tarjeta
    ],
)
def test_pii_cvv_split_does_not_mask_other_series(policy: PiiPolicy, text: str) -> None:
    assert mask_pii(text, policy=policy) == (text, _counts())


def test_pii_phone_after_isbn_text_is_still_masked() -> None:
    text = "ISBN agotado, teléfono 612-345-6789"
    for policy in PII_POLICIES:
        assert mask_pii(text, policy=policy) == (
            "ISBN agotado, teléfono <PHONE>",
            _counts(phone=1),
        )


def test_data_source_pii_policy_defaults_to_strict_and_rejects_unknown() -> None:
    kwargs = _source_kwargs("src_es", "es", revision=None)
    assert DataSourceConfig(**kwargs).pii_policy == "strict"  # type: ignore[arg-type]
    assert DataSourceConfig(**kwargs, pii_policy="curated").pii_policy == "curated"  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pii_policy"):
        DataSourceConfig(**kwargs, pii_policy="laxa")  # type: ignore[arg-type]


@needs_data("datasketch")
def test_dedup_exact_and_minhash_near_duplicates() -> None:
    dedup = DocumentDeduplicator(DataDedupConfig(minhash_num_perm=64, minhash_threshold=0.80))
    base = (
        "La arquitectura Transformer utiliza mecanismos de atención causal para procesar "
        "secuencias de texto de manera eficiente en entrenamientos autorregresivos "
        "sobre hardware limitado con memoria controlada y reproducibilidad total."
    )
    near_copy = (
        "La arquitectura Transformer utiliza mecanismos de atención causal para procesar "
        "secuencias de texto de manera eficiente en entrenamientos autorregresivos "
        "sobre hardware limitado con memoria controlada y reproducibilidad completa."
    )
    distinct = (
        "En astronomía observacional los telescopios espaciales captan radiación infrarroja "
        "emitida por galaxias muy distantes formadas en los primeros mil millones de años."
    )

    assert dedup.is_duplicate_and_add("d1", base) == (False, None)
    assert dedup.is_duplicate_and_add("d2", base.upper()) == (True, "exact_dup")
    assert dedup.is_duplicate_and_add("d3", near_copy) == (True, "near_dup")
    assert dedup.is_duplicate_and_add("d4", distinct) == (False, None)


def _reference_shingles(text: str, n: int = 5) -> set[str]:
    words = text.lower().split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _word_shingle_jaccard(a: str, b: str, n: int = 5) -> float:
    """Jaccard exacto de referencia, calculado aparte del deduplicador."""
    first, second = _reference_shingles(a, n), _reference_shingles(b, n)
    return len(first & second) / len(first | second)


def _dedup_cfg(mode: str) -> DataDedupConfig:
    return DataDedupConfig(minhash_num_perm=64, minhash_threshold=0.80, verify_similarity=mode)  # type: ignore[arg-type]


def _words(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


# Par fijo que LSH propone como candidato pero cuyo Jaccard real no llega a 0.80.
# `datasketch` usa semilla fija, así que el resultado es determinista.
_FP_FIRST = " ".join(_words("base31x", 100))
_FP_SECOND = " ".join(_words("base31x", 80) + _words("alt31x", 20))


def test_dedup_verify_similarity_defaults_to_none_and_rejects_unknown() -> None:
    assert DataDedupConfig().verify_similarity == "none"
    for name in ("pretrain_v1.yaml", "anneal_v1.yaml"):
        cfg = load_project_config(
            REPO_ROOT / "configs" / "base.yaml",
            override_paths=(REPO_ROOT / "configs" / "data" / name,),
            env={},
        )
        assert cfg.data_pipeline is not None
        assert cfg.data_pipeline.dedup.verify_similarity == "none"
    with pytest.raises(ValueError, match="verify_similarity"):
        _dedup_cfg("aproximada")


@needs_data("datasketch")
@pytest.mark.parametrize("mode", ["none", "minhash", "exact"])
def test_dedup_keeps_first_and_rejects_real_duplicates(mode: str) -> None:
    dedup = DocumentDeduplicator(_dedup_cfg(mode))
    first = " ".join(_words("palabra", 100))
    near = " ".join(_words("palabra", 98) + _words("cambio", 2))
    assert _word_shingle_jaccard(first, near) >= 0.80

    assert dedup.is_duplicate_and_add("first", first) == (False, None)
    assert dedup.is_duplicate_and_add("exact", f"  {first.upper()} ") == (True, "exact_dup")
    assert dedup.is_duplicate_and_add("near", near) == (True, "near_dup")
    assert "first" in dedup._lsh
    assert "exact" not in dedup._lsh
    assert "near" not in dedup._lsh
    assert dedup.lsh_false_positives_avoided == 0


@needs_data("datasketch")
def test_dedup_none_discards_lsh_false_positive() -> None:
    assert _word_shingle_jaccard(_FP_FIRST, _FP_SECOND) < 0.80
    dedup = DocumentDeduplicator(_dedup_cfg("none"))

    assert dedup.is_duplicate_and_add("first", _FP_FIRST) == (False, None)
    assert dedup.is_duplicate_and_add("second", _FP_SECOND) == (True, "near_dup")
    assert "second" not in dedup._lsh
    assert dedup.lsh_false_positives_avoided == 0


@needs_data("datasketch")
@pytest.mark.parametrize("mode", ["minhash", "exact"])
def test_dedup_confirmation_keeps_and_indexes_lsh_false_positive(mode: str) -> None:
    dedup = DocumentDeduplicator(_dedup_cfg(mode))
    near_second = " ".join(_words("base31x", 80) + _words("alt31x", 19) + ["final"])
    assert _word_shingle_jaccard(_FP_SECOND, near_second) >= 0.80
    assert _word_shingle_jaccard(_FP_FIRST, near_second) < 0.80

    assert dedup.is_duplicate_and_add("first", _FP_FIRST) == (False, None)
    assert dedup.is_duplicate_and_add("second", _FP_SECOND) == (False, None)
    assert dedup.lsh_false_positives_avoided == 1
    assert "second" in dedup._lsh

    # Solo "second" supera el umbral: queda registrado y se compara contra todos.
    query = dedup._minhash_cls(num_perm=64)
    query.update_batch([s.encode() for s in _reference_shingles(near_second)])
    assert sorted(dedup._lsh.query(query)) == ["first", "second"]
    assert dedup.is_duplicate_and_add("third", near_second) == (True, "near_dup")
    assert dedup.lsh_false_positives_avoided == 1


def _synthetic_bilingual_docs() -> tuple[list[str], list[str]]:
    """Documentos sintéticos ES (30 + 1 duplicado exacto) y EN (30), con PII."""
    es_topics = [
        "astronomía", "biología", "historia", "ingeniería", "matemáticas",
        "geología", "literatura", "física", "química", "economía",
        "arquitectura", "filosofía", "robótica", "medicina", "oceanografía",
        "botánica", "música", "sociología", "lingüística", "informática",
        "ecología", "paleontología", "cartografía", "climatología", "estadística",
        "óptica", "acústica", "mecánica", "genética", "neurociencia",
    ]
    en_topics = [
        "astronomy", "biology", "history", "engineering", "mathematics",
        "geology", "literature", "physics", "chemistry", "economics",
        "architecture", "philosophy", "robotics", "medicine", "oceanography",
        "botany", "music", "sociology", "linguistics", "computing",
        "ecology", "paleontology", "cartography", "climatology", "statistics",
        "optics", "acoustics", "mechanics", "genetics", "neuroscience",
    ]

    es_verbs = [
        "estudian", "analizan", "investigan", "documentan", "exploran",
        "comparan", "modelan", "evalúan", "miden", "simulan",
    ]
    es_places = [
        "Madrid", "Ciudad de México", "Bogotá", "Buenos Aires", "Lima",
        "Santiago", "Quito", "Montevideo", "San José", "Valencia",
    ]
    en_verbs = [
        "investigate", "analyze", "explore", "measure", "simulate",
        "compare", "evaluate", "model", "document", "benchmark",
    ]
    en_places = [
        "Boston", "London", "Toronto", "Dublin", "Seattle",
        "Austin", "Sydney", "Edinburgh", "Chicago", "Montreal",
    ]

    es_docs: list[str] = []
    for idx, topic in enumerate(es_topics):
        verb = es_verbs[idx % len(es_verbs)]
        city = es_places[(idx * 3) % len(es_places)]
        doc = (
            f"Informe {idx} publicado en {city} sobre {topic} en el siglo XXI. "
            f"Equipos locales {verb} patrones nuevos de {topic} con experimentos "
            f"reproducibles y datos verificados del proyecto código alpha-{idx * 13}. "
            f"Sus resultados en {city} aportan métricas originales sobre {topic} "
            f"durante {1990 + idx}. Contacto: editor{idx}@revista.org."
        )
        es_docs.append(doc)
    # Inyectar duplicado exacto
    es_docs.append(doc)

    en_docs: list[str] = []
    for idx, topic in enumerate(en_topics):
        verb = en_verbs[idx % len(en_verbs)]
        city = en_places[(idx * 3) % len(en_places)]
        doc = (
            f"Report {idx} published in {city} covering modern {topic} discoveries. "
            f"Research groups {verb} core mechanisms of {topic} using reproducible "
            f"benchmarks and curated archives from project code beta-{idx * 17}. "
            f"Findings from {city} introduce distinct evidence about {topic} "
            f"recorded in {1990 + idx}. Editorial contact: editor{idx}@journal.org."
        )
        en_docs.append(doc)
    return es_docs, en_docs


@needs_data("datasketch", "fast_langdetect")
def test_end_to_end_process_decontam_and_uint16_memmap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    tok_out_dir = tmp_path / "tokenized"
    raw_dir.mkdir()

    # Crear dos shards crudos sintéticos ES y EN con duplicados y PII intencionados
    es_docs, en_docs = _synthetic_bilingual_docs()
    with gzip.open(raw_dir / "src_es.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in es_docs:
            fh.write(json.dumps({"text": doc, "source": "src_es", "lang": "es"}) + "\n")
    with gzip.open(raw_dir / "src_en.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in en_docs:
            fh.write(json.dumps({"text": doc, "source": "src_en", "lang": "en"}) + "\n")

    dp_cfg = DataPipelineConfig(
        version="test",
        tokenizer_dir=TOKENIZER_DIR,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        tokenized_dir=tok_out_dir,
        shuffle_buckets=4,
        val_tokens_per_lang=200,
        test_tokens_per_lang=200,
        quality=DataQualityConfig(min_chars=100, lang_confidence_threshold=0.70),
        sources=(
            DataSourceConfig(
                id="src_es",
                hf_repo="local/es",
                category="test",
                language="es",
                license="MIT",
                raw_target_mb=1.0,
                clean_target_mb=1.0,
            ),
            DataSourceConfig(
                id="src_en",
                hf_repo="local/en",
                category="test",
                language="en",
                license="MIT",
                raw_target_mb=1.0,
                clean_target_mb=1.0,
            ),
        ),
    )

    proc_manifest, samples = process_raw_to_clean(dp_cfg, raw_dir, proc_dir)
    assert proc_manifest["summary"]["total_kept_docs"] == 60
    assert len(samples["src_es"]) == 5

    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    meta = pack_tokenized_dataset(
        dp_cfg,
        proc_dir,
        tok_out_dir,
        tokenizer,
        seed=42,
        val_tokens_per_lang=200,
        test_tokens_per_lang=200,
    )
    assert meta["anti_contamination"]["verified_remaining_overlap"] == 0
    for split_name in ("train", "val_es", "val_en", "test_es", "test_en"):
        bin_path = tok_out_dir / f"{split_name}.bin"
        assert bin_path.exists()
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        assert len(mm) == meta["splits"][split_name]["tokens"]
        assert len(mm) > 0
        assert int(mm.max()) < tokenizer.vocab_size
        assert tokenizer.eos_id in mm
        decoded = tokenizer.decode([int(x) for x in mm[:40]])
        assert "<EMAIL>" in decoded or len(decoded) > 20
        del mm


def test_built_dataset_v1_meets_phase_03_contract() -> None:
    if not DATASET_V1_META.exists():
        return
    meta = json.loads(DATASET_V1_META.read_text(encoding="utf-8"))
    assert meta["dtype"] == "uint16"
    assert meta["anti_contamination"]["verified_remaining_overlap"] == 0
    train_info = meta["splits"]["train"]
    assert train_info["tokens"] >= 220_000_000
    assert 50.0 <= train_info["es_token_share_pct"] <= 60.0
    for split_name in ("train", "val_es", "val_en", "test_es", "test_en"):
        assert (DATASET_V1_META.parent / f"{split_name}.bin").exists()
        assert meta["splits"][split_name]["tokens"] > 0


def test_anneal_v1_config_and_skip_rows_contract() -> None:
    from ciryn.config import load_project_config

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / "configs" / "base.yaml",
        override_paths=(repo / "configs" / "data" / "anneal_v1.yaml",),
        env={},
    )
    assert cfg.data_pipeline is not None
    dp = cfg.data_pipeline
    assert dp.version == "anneal_v1"
    assert len(dp.sources) == 5
    assert all(s.shard_num >= 2 and s.shard_index >= 1 for s in dp.sources)
    assert dp.quality.min_chars >= 450
    assert dp.quality.lang_confidence_threshold >= 0.85

    anneal_meta_path = repo / "data" / "tokenized" / "anneal_v1" / "meta.json"
    if anneal_meta_path.exists():
        meta = json.loads(anneal_meta_path.read_text(encoding="utf-8"))
        assert meta["dtype"] == "uint16"
        assert meta["anti_contamination"]["verified_remaining_overlap"] == 0
        tr = meta["splits"]["train"]
        assert tr["tokens"] >= 30_000_000
        assert 48.0 <= tr["es_token_share_pct"] <= 62.0


# --- Fase 18: reproducibilidad de ingesta HF (L-16) -------------------------------------


def _source_kwargs(src_id: str, lang: str, **extra: object) -> dict[str, object]:
    return {
        "id": src_id,
        "hf_repo": f"org/{src_id}",
        "category": "web",
        "language": lang,
        "license": "ODC-By 1.0",
        "raw_target_mb": 1.0,
        "clean_target_mb": 0.5,
        **extra,
    }


def _ingest_cfg(*, revision_es: str | None, revision_en: str | None) -> DataPipelineConfig:
    return DataPipelineConfig(
        sources=(
            DataSourceConfig(**_source_kwargs("src_es", "es", revision=revision_es)),  # type: ignore[arg-type]
            DataSourceConfig(**_source_kwargs("src_en", "en", revision=revision_en)),  # type: ignore[arg-type]
        )
    )


class _FakeDatasets:
    """Sustituto de `datasets` que registra las llamadas a `load_dataset`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        # Textos por repositorio; si falta, se devuelven 5 documentos genéricos.
        self.texts_by_repo: dict[str, list[str]] = {}

    def load_dataset(self, repo: str, **kwargs: object) -> list[dict[str, str]]:
        self.calls.append((repo, dict(kwargs)))
        if repo in self.texts_by_repo:
            return [{"text": t} for t in self.texts_by_repo[repo]]
        return [{"text": f"documento {i} de {repo}"} for i in range(5)]


@pytest.fixture
def fake_datasets(monkeypatch: pytest.MonkeyPatch) -> _FakeDatasets:
    from ciryn._optional import import_data_extra

    fake = _FakeDatasets()

    # Solo se sustituye `datasets`; `pyarrow` sigue siendo el real.
    def _import(module: str, *, feature: str) -> object:
        return fake if module == "datasets" else import_data_extra(module, feature=feature)

    monkeypatch.setattr("ciryn.data.ingest.import_data_extra", _import)
    return fake


def test_revision_is_passed_to_load_dataset_and_saved_in_manifest(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from ciryn.data import ingest_raw_sources

    cfg = _ingest_cfg(revision_es="a" * 40, revision_en=None)
    manifest = ingest_raw_sources(cfg, tmp_path)

    by_repo = dict(fake_datasets.calls)
    assert by_repo["org/src_es"]["revision"] == "a" * 40
    assert "revision" not in by_repo["org/src_en"]

    on_disk = json.loads((tmp_path / "raw_manifest.json").read_text(encoding="utf-8"))
    revisions = {s["id"]: s["revision"] for s in on_disk["sources"]}
    assert revisions == {"src_es": "a" * 40, "src_en": None}
    assert {s["id"]: s["revision"] for s in manifest["sources"]} == revisions


def test_require_revision_fails_before_any_download(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from ciryn.data import ingest_raw_sources

    cfg = _ingest_cfg(revision_es="a" * 40, revision_en=None)
    with pytest.raises(ValueError, match="src_en"):
        ingest_raw_sources(cfg, tmp_path, require_revision=True)
    assert fake_datasets.calls == []
    assert not (tmp_path / "raw_manifest.json").exists()

    pinned = _ingest_cfg(revision_es="a" * 40, revision_en="b" * 40)
    ingest_raw_sources(pinned, tmp_path, require_revision=True)
    assert len(fake_datasets.calls) == 2


@pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
def test_blank_revision_is_rejected_by_schema(bad: str) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="revision"):
        DataSourceConfig(**_source_kwargs("src_es", "es", revision=bad))  # type: ignore[arg-type]


def test_changing_revision_invalidates_cached_shard(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from ciryn.data import ingest_raw_sources

    cfg_v1 = _ingest_cfg(revision_es="a" * 40, revision_en="b" * 40)
    ingest_raw_sources(cfg_v1, tmp_path)
    assert len(fake_datasets.calls) == 2

    # Misma revisión: se reutilizan ambos shards verificados.
    ingest_raw_sources(cfg_v1, tmp_path)
    assert len(fake_datasets.calls) == 2

    # Solo cambia la revisión de `src_es`: se vuelve a ingerir únicamente esa fuente.
    cfg_v2 = _ingest_cfg(revision_es="c" * 40, revision_en="b" * 40)
    manifest = ingest_raw_sources(cfg_v2, tmp_path)
    assert [c[0] for c in fake_datasets.calls[2:]] == ["org/src_es"]
    assert fake_datasets.calls[2][1]["revision"] == "c" * 40
    assert {s["id"]: s["revision"] for s in manifest["sources"]} == {
        "src_es": "c" * 40,
        "src_en": "b" * 40,
    }

    # Fijar una revisión sobre un shard previo sin revisión también invalida el caché.
    fake_datasets.calls.clear()
    legacy = _ingest_cfg(revision_es=None, revision_en=None)
    ingest_raw_sources(legacy, tmp_path)
    assert len(fake_datasets.calls) == 2


@pytest.mark.parametrize("name", ["pretrain_v1.yaml", "anneal_v1.yaml"])
def test_existing_data_configs_still_validate_without_revision(name: str) -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / "configs" / "data" / name,),
        env={},
    )
    assert cfg.data_pipeline is not None
    assert all(s.revision is None for s in cfg.data_pipeline.sources)


def test_process_raw_to_clean_applies_each_source_pii_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("datasketch")
    monkeypatch.setattr("ciryn.data.pack.matches_language", lambda *args, **kwargs: True)

    cfg = DataPipelineConfig(
        quality=DataQualityConfig(min_chars=20),
        sources=(
            DataSourceConfig(**_source_kwargs("src_es", "es", pii_policy="curated")),  # type: ignore[arg-type]
            DataSourceConfig(**_source_kwargs("src_en", "en")),  # type: ignore[arg-type]
        ),
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    texts = {
        "src_es": (
            "La documentación técnica usa la cuenta admin@example.com en sus ejemplos "
            "para explicar cómo se configura un servidor de correo desde cero y cómo "
            "se revisan los permisos de cada persona antes de publicar el servicio."
        ),
        "src_en": (
            "The technical documentation uses admin@example.com in all of its examples "
            "to explain how a mail server is configured from scratch and how every "
            "account permission is reviewed before the service is finally published."
        ),
    }
    for src_id, text in texts.items():
        with gzip.open(raw_dir / f"{src_id}.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": text}) + "\n")

    manifest, samples = process_raw_to_clean(cfg, raw_dir, tmp_path / "processed")

    assert samples == {
        "src_es": [texts["src_es"]],
        "src_en": [texts["src_en"].replace("admin@example.com", "<EMAIL>")],
    }
    emails = {src["id"]: src["pii_masked_counts"]["email"] for src in manifest["sources"]}
    assert emails == {"src_es": 0, "src_en": 1}


# --- Hito 2: ETL Parquet (#9), retención de Capa 1 (#3) y auditoría de dedup -------------


def test_data_pipeline_defaults_keep_v1_storage_and_retention() -> None:
    from pydantic import ValidationError

    cfg = _ingest_cfg(revision_es=None, revision_en=None)
    assert cfg.storage_format == "jsonl_gz"
    assert cfg.raw_retention_days is None
    for name in ("pretrain_v1.yaml", "anneal_v1.yaml"):
        loaded = load_project_config(
            REPO_ROOT / "configs" / "base.yaml",
            override_paths=(REPO_ROOT / "configs" / "data" / name,),
            env={},
        )
        assert loaded.data_pipeline is not None
        assert loaded.data_pipeline.storage_format == "jsonl_gz"
        assert loaded.data_pipeline.raw_retention_days is None

    sources = cfg.sources
    assert DataPipelineConfig(sources=sources, raw_retention_days=1).raw_retention_days == 1
    assert DataPipelineConfig(sources=sources, raw_retention_days=3650).raw_retention_days == 3650
    for bad_days in (0, -5, 3651):
        with pytest.raises(ValidationError, match="raw_retention_days"):
            DataPipelineConfig(sources=sources, raw_retention_days=bad_days)
    with pytest.raises(ValidationError, match="storage_format"):
        DataPipelineConfig(sources=sources, storage_format="csv")  # type: ignore[arg-type]


def test_default_ingest_keeps_v1_jsonl_layout(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from ciryn.data.ingest import ingest_raw_sources

    manifest = ingest_raw_sources(_ingest_cfg(revision_es=None, revision_en=None), tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "raw_manifest.json",
        "src_en.jsonl.gz",
        "src_es.jsonl.gz",
    ]
    assert "retention_policy" not in manifest
    on_disk = json.loads((tmp_path / "raw_manifest.json").read_text(encoding="utf-8"))
    assert "retention_policy" not in on_disk
    assert on_disk["storage_format"] == "jsonl_gz"
    with gzip.open(tmp_path / "src_es.jsonl.gz", "rt", encoding="utf-8") as fh:
        first = json.loads(fh.readline())
    assert first == {"text": "documento 0 de org/src_es", "source": "src_es", "lang": "es"}


def _e2e_cfg(base: Path, storage_format: str) -> DataPipelineConfig:
    return DataPipelineConfig(
        version="test",
        tokenizer_dir=TOKENIZER_DIR,
        raw_dir=base / "raw",
        processed_dir=base / "processed",
        tokenized_dir=base / "tokenized",
        shuffle_buckets=4,
        val_tokens_per_lang=200,
        test_tokens_per_lang=200,
        quality=DataQualityConfig(min_chars=100, lang_confidence_threshold=0.70),
        storage_format=storage_format,  # type: ignore[arg-type]
        sources=(
            DataSourceConfig(**_source_kwargs("src_es", "es", clean_target_mb=1.0)),  # type: ignore[arg-type]
            DataSourceConfig(**_source_kwargs("src_en", "en", clean_target_mb=1.0)),  # type: ignore[arg-type]
        ),
    )


def _run_full_pipeline(
    base: Path, storage_format: str
) -> tuple[DataPipelineConfig, dict[str, Any], dict[str, Any], dict[str, Any]]:
    from ciryn.data.ingest import ingest_raw_sources

    cfg = _e2e_cfg(base, storage_format)
    raw_manifest = ingest_raw_sources(cfg, cfg.raw_dir)
    proc_manifest, _ = process_raw_to_clean(cfg, cfg.raw_dir, cfg.processed_dir)
    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    meta = pack_tokenized_dataset(
        cfg,
        cfg.processed_dir,
        cfg.tokenized_dir,
        tokenizer,
        seed=42,
        val_tokens_per_lang=200,
        test_tokens_per_lang=200,
    )
    return cfg, raw_manifest, proc_manifest, meta


def _sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_data("datasketch", "fast_langdetect", "pyarrow")
def test_parquet_end_to_end_matches_jsonl_pipeline(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    import pyarrow.parquet as pq

    from ciryn.data.pack import _verify_existing_processed

    es_docs, en_docs = _synthetic_bilingual_docs()
    fake_datasets.texts_by_repo = {"org/src_es": es_docs, "org/src_en": en_docs}

    _, _, jsonl_proc, jsonl_meta = _run_full_pipeline(tmp_path / "jsonl", "jsonl_gz")
    cfg, raw_manifest, proc_manifest, meta = _run_full_pipeline(tmp_path / "pq", "parquet")

    # Capa cruda: solo `.parquet`, esquema explícito, zstd, SHA-256 y revisión en el manifiesto.
    raw_dir = cfg.raw_dir
    assert sorted(p.name for p in raw_dir.iterdir()) == [
        "raw_manifest.json",
        "src_en.parquet",
        "src_es.parquet",
    ]
    assert raw_manifest["storage_format"] == "parquet"
    for entry in raw_manifest["sources"]:
        path = raw_dir / entry["file"]
        assert entry["file"] == f"{entry['id']}.parquet"
        assert entry["sha256"] == _sha256_of(path)
        assert entry["revision"] is None
        pf = pq.ParquetFile(path)
        assert pf.schema_arrow.names == ["text", "source", "lang"]
        assert all(str(t) == "string" for t in pf.schema_arrow.types)
        assert pf.metadata.row_group(0).column(0).compression == "ZSTD"
        assert pf.metadata.num_rows == entry["written_docs"]
    es_rows = pq.read_table(raw_dir / "src_es.parquet").to_pylist()
    assert [r["text"] for r in es_rows] == es_docs
    assert {(r["source"], r["lang"]) for r in es_rows} == {("src_es", "es")}

    # Capa procesada: `processed_{lang}.parquet` con `doc_hash` y verificación SHA-256.
    proc_dir = cfg.processed_dir
    assert proc_manifest["storage_format"] == "parquet"
    assert sorted(proc_manifest["files"]) == ["processed_en.parquet", "processed_es.parquet"]
    assert not list(proc_dir.glob("*.jsonl.gz"))
    for name, info in proc_manifest["files"].items():
        assert info["sha256"] == _sha256_of(proc_dir / name)
        schema = pq.ParquetFile(proc_dir / name).schema_arrow
        assert schema.names == ["id", "source", "lang", "doc_hash", "bytes", "text"]
    assert proc_manifest["summary"]["total_kept_docs"] == 60
    assert proc_manifest["summary"] == jsonl_proc["summary"]

    # Auditoría de dedup: por idioma y total, coherente con las estadísticas por fuente.
    dedup_summary = proc_manifest["dedup_summary"]
    assert dedup_summary["verify_similarity"] == "none"
    for lang in ("es", "en"):
        stats = [s for s in proc_manifest["sources"] if s["language"] == lang]
        assert dedup_summary[lang]["rejected_exact_dup"] == sum(
            s["rejected_exact_dup"] for s in stats
        )
        assert isinstance(dedup_summary[lang]["lsh_false_positives_avoided"], int)
    assert dedup_summary["es"]["rejected_exact_dup"] == 1
    for key in ("rejected_exact_dup", "rejected_near_dup", "lsh_false_positives_avoided"):
        assert dedup_summary["total"][key] == dedup_summary["es"][key] + dedup_summary["en"][key]

    # Reutilización: el formato se detecta del manifiesto y se exige el esperado.
    cached = _verify_existing_processed(proc_dir)
    assert cached is not None
    cached_manifest, samples = cached
    assert cached_manifest == proc_manifest
    assert len(samples["src_es"]) == 5
    assert len(samples["src_en"]) == 5
    assert _verify_existing_processed(proc_dir, expected_format="jsonl_gz") is None
    reused, _ = process_raw_to_clean(cfg, raw_dir, proc_dir, reuse_existing=True)
    assert reused["created_at"] == proc_manifest["created_at"]

    # Binarios uint16 válidos e idénticos a los del pipeline `.jsonl.gz`.
    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    assert meta["anti_contamination"]["verified_remaining_overlap"] == 0
    for split_name in ("train", "val_es", "val_en", "test_es", "test_en"):
        bin_path = cfg.tokenized_dir / f"{split_name}.bin"
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        assert len(mm) == meta["splits"][split_name]["tokens"] > 0
        assert int(mm.max()) < tokenizer.vocab_size
        assert tokenizer.eos_id in mm
        del mm
        assert meta["splits"][split_name]["sha256"] == jsonl_meta["splits"][split_name]["sha256"]

    # Un byte alterado invalida la reutilización.
    target = proc_dir / "processed_es.parquet"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0xFF
    target.write_bytes(bytes(data))
    assert _verify_existing_processed(proc_dir) is None


def _alpha_words(prefix: str, count: int) -> list[str]:
    """Palabras distintas solo con letras: `prefixaa`, `prefixab`, ..."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [f"{prefix}{letters[i // 26]}{letters[i % 26]}" for i in range(count)]


@needs_data("datasketch")
@pytest.mark.parametrize("storage_format", ["jsonl_gz", "parquet"])
def test_lsh_false_positives_avoided_is_recorded_per_language(
    storage_format: str,
    tmp_path: Path,
    fake_datasets: _FakeDatasets,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ciryn.data.ingest import ingest_raw_sources

    if storage_format == "parquet":
        pytest.importorskip("pyarrow")
    monkeypatch.setattr("ciryn.data.pack.matches_language", lambda *args, **kwargs: True)
    # Par solo con letras (pasa `low_alpha`) que LSH propone como candidato aunque su
    # Jaccard real es < 0.80. `datasketch` usa semilla fija: el resultado es determinista.
    fp_first = " ".join(_alpha_words("lema", 100))
    fp_second = " ".join(_alpha_words("lema", 83) + _alpha_words("alt", 17))
    assert _word_shingle_jaccard(fp_first, fp_second) < 0.80
    fake_datasets.texts_by_repo = {
        "org/src_es": [fp_first, fp_second],
        "org/src_en": [
            " ".join(_alpha_words("solo", 100)),
            " ".join(_alpha_words("otro", 100)),
        ],
    }
    cfg = DataPipelineConfig(
        quality=DataQualityConfig(min_chars=20),
        dedup=_dedup_cfg("exact"),
        storage_format=storage_format,  # type: ignore[arg-type]
        sources=(
            DataSourceConfig(**_source_kwargs("src_es", "es")),  # type: ignore[arg-type]
            DataSourceConfig(**_source_kwargs("src_en", "en")),  # type: ignore[arg-type]
        ),
    )
    ingest_raw_sources(cfg, tmp_path / "raw")
    manifest, _ = process_raw_to_clean(cfg, tmp_path / "raw", tmp_path / "processed")

    on_disk = json.loads(
        (tmp_path / "processed" / "processed_manifest.json").read_text(encoding="utf-8")
    )
    assert on_disk["dedup_summary"] == manifest["dedup_summary"]
    summary = on_disk["dedup_summary"]
    assert summary["verify_similarity"] == "exact"
    assert summary["es"] == {
        "rejected_exact_dup": 0,
        "rejected_near_dup": 0,
        "lsh_false_positives_avoided": 1,
    }
    assert summary["en"]["lsh_false_positives_avoided"] == 0
    assert summary["total"]["lsh_false_positives_avoided"] == 1
    kept = {s["id"]: s["kept_docs"] for s in on_disk["sources"]}
    assert kept == {"src_es": 2, "src_en": 2}


def _retention_cfg(days: int | None, storage_format: str = "jsonl_gz") -> DataPipelineConfig:
    return DataPipelineConfig(
        raw_retention_days=days,
        storage_format=storage_format,  # type: ignore[arg-type]
        sources=_ingest_cfg(revision_es=None, revision_en=None).sources,
    )


def test_ingest_writes_auditable_retention_policy(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime, timedelta

    from ciryn.data.ingest import ingest_raw_sources

    manifest = ingest_raw_sources(_retention_cfg(30), tmp_path)
    on_disk = json.loads((tmp_path / "raw_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["retention_policy"] == manifest["retention_policy"]
    policy = on_disk["retention_policy"]
    assert policy["retention_days"] == 30
    created = datetime.fromisoformat(on_disk["created_at"])
    expires = datetime.fromisoformat(policy["expires_at"])
    assert created.utcoffset() == timedelta(0)
    assert expires - created == timedelta(days=30)


def test_purge_without_retention_policy_deletes_nothing(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import UTC, datetime

    from ciryn.data.ingest import ingest_raw_sources, purge_expired_raw_shards

    ingest_raw_sources(_retention_cfg(None), tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    report = purge_expired_raw_shards(
        tmp_path, now=datetime(2999, 1, 1, tzinfo=UTC), dry_run=False
    )

    assert report["expired"] is False
    assert report["reason"] == "no_retention_policy"
    assert report["candidates"] == []
    assert report["purged_files"] == []
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_purge_before_expiry_deletes_nothing(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime, timedelta

    from ciryn.data.ingest import ingest_raw_sources, purge_expired_raw_shards

    manifest = ingest_raw_sources(_retention_cfg(30), tmp_path)
    expires = datetime.fromisoformat(manifest["retention_policy"]["expires_at"])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    report = purge_expired_raw_shards(
        tmp_path, now=expires - timedelta(seconds=1), dry_run=False
    )

    assert report["expired"] is False
    assert report["reason"] == "not_expired"
    assert report["candidates"] == []
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("storage_format", ["jsonl_gz", "parquet"])
def test_purge_after_expiry_dry_run_only_lists_candidates(
    storage_format: str, tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime, timedelta

    from ciryn.data.ingest import ingest_raw_sources, purge_expired_raw_shards

    if storage_format == "parquet":
        pytest.importorskip("pyarrow")
    ext = ".parquet" if storage_format == "parquet" else ".jsonl.gz"
    manifest = ingest_raw_sources(_retention_cfg(7, storage_format), tmp_path)
    expires = datetime.fromisoformat(manifest["retention_policy"]["expires_at"])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    report = purge_expired_raw_shards(tmp_path, now=expires + timedelta(days=1))

    assert report["dry_run"] is True
    assert report["expired"] is True
    assert report["candidates"] == [f"src_es{ext}", f"src_en{ext}"]
    assert report["purged_files"] == []
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_purge_after_expiry_deletes_only_listed_shards_and_keeps_audit_trail(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime

    from ciryn.data.ingest import ingest_raw_sources, purge_expired_raw_shards

    raw_dir = tmp_path / "raw"
    manifest = ingest_raw_sources(_retention_cfg(7), raw_dir)
    # Entradas manipuladas que nunca deben borrarse: el propio manifiesto y una ruta externa.
    outside = tmp_path / "outside.jsonl.gz"
    outside.write_bytes(b"fuera de raw_dir")
    manifest["sources"].append({"id": "evil_up", "file": "../outside.jsonl.gz"})
    manifest["sources"].append({"id": "evil_manifest", "file": "raw_manifest.json"})
    (raw_dir / "raw_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    notes = raw_dir / "notas.txt"
    notes.write_text("no es un shard listado", encoding="utf-8")

    now = datetime.fromisoformat(manifest["retention_policy"]["expires_at"])
    report = purge_expired_raw_shards(raw_dir, now=now, dry_run=False)

    assert report["expired"] is True
    assert report["purged_files"] == ["src_es.jsonl.gz", "src_en.jsonl.gz"]
    assert not (raw_dir / "src_es.jsonl.gz").exists()
    assert not (raw_dir / "src_en.jsonl.gz").exists()
    assert outside.exists()
    assert notes.exists()
    assert not (raw_dir / "raw_manifest.json.tmp").exists()

    raw_bytes = (raw_dir / "raw_manifest.json").read_bytes()
    assert b"\r\n" not in raw_bytes
    after = json.loads(raw_bytes.decode("utf-8"))
    policy = after["retention_policy"]
    assert policy["purged_at"] == now.isoformat()
    assert policy["purged_files"] == ["src_en.jsonl.gz", "src_es.jsonl.gz"]
    assert policy["retention_days"] == 7
    # La traza de origen (SHA-256, revisión) se conserva tras el borrado.
    assert after["sources"] == manifest["sources"]

    # Repetir la purga no reescribe la traza.
    again = purge_expired_raw_shards(raw_dir, now=datetime(2999, 1, 1, tzinfo=now.tzinfo))
    assert again["candidates"] == []
    again_real = purge_expired_raw_shards(
        raw_dir, now=datetime(2999, 1, 1, tzinfo=now.tzinfo), dry_run=False
    )
    assert again_real["purged_files"] == []
    assert (raw_dir / "raw_manifest.json").read_bytes() == raw_bytes


def test_purge_rejects_naive_now_and_missing_manifest(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime

    from ciryn.data.ingest import ingest_raw_sources, purge_expired_raw_shards

    with pytest.raises(FileNotFoundError):
        purge_expired_raw_shards(tmp_path)
    ingest_raw_sources(_retention_cfg(7), tmp_path)
    with pytest.raises(ValueError, match="zona horaria"):
        purge_expired_raw_shards(tmp_path, now=datetime(2999, 1, 1), dry_run=False)
    assert (tmp_path / "src_es.jsonl.gz").exists()


def test_data_modules_import_without_pyarrow() -> None:
    import subprocess
    import sys

    code = "\n".join(
        [
            "import sys",
            "import ciryn.data.ingest, ciryn.data.pack",
            "assert 'pyarrow' not in sys.modules, 'pyarrow importado a nivel de módulo'",
            "sys.modules['pyarrow'] = None",
            "sys.modules['pyarrow.parquet'] = None",
            "from pathlib import Path",
            "from ciryn.data.pack import _iter_shard_rows",
            "try:",
            "    next(_iter_shard_rows(Path('x.parquet')))",
            "except ImportError as exc:",
            "    assert 'uv sync --extra data' in str(exc), exc",
            "else:",
            "    raise AssertionError('se esperaba ImportError')",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --- Fase 18: descontaminación 13-gramas contra CIRYN-Eval-Blind-v1 ------------------------


@needs_data("datasketch", "fast_langdetect")
def test_pack_drops_train_doc_sharing_ngram_with_blind_eval(tmp_path: Path) -> None:
    es_docs, en_docs = _synthetic_bilingual_docs()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with gzip.open(raw_dir / "src_es.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in es_docs:
            fh.write(json.dumps({"text": doc, "source": "src_es", "lang": "es"}) + "\n")
    with gzip.open(raw_dir / "src_en.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in en_docs:
            fh.write(json.dumps({"text": doc, "source": "src_en", "lang": "en"}) + "\n")
    cfg = _e2e_cfg(tmp_path, "jsonl_gz")
    process_raw_to_clean(cfg, raw_dir, cfg.processed_dir)
    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)

    def _pack(out: Path, extra: list[str] | None) -> dict[str, Any]:
        return pack_tokenized_dataset(
            cfg,
            cfg.processed_dir,
            out,
            tokenizer,
            seed=42,
            val_tokens_per_lang=200,
            test_tokens_per_lang=200,
            extra_eval_texts=extra,
        )

    def _decode(path: Path) -> str:
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        text = tokenizer.decode([int(x) for x in mm])
        del mm
        return text

    base_dir = tmp_path / "tok_base"
    base = _pack(base_dir, None)
    assert "extra_eval_texts_count" not in base["anti_contamination"]
    assert base["anti_contamination"]["verified_remaining_overlap"] == 0
    base_train = _decode(base_dir / "train.bin")

    # Elegir un documento ES que quedó en train (no en val/test) en la corrida base.
    target_idx = next(
        idx for idx in range(29) if f"Informe {idx} publicado en" in base_train
    )
    marker = f"Informe {target_idx} publicado en"
    assert base_train.count(marker) == 1
    # Exactamente un 13-grama, que contiene el número del informe y por tanto es único.
    blind_question = " ".join(es_docs[target_idx].split()[:13])
    assert len(blind_question.split()) == 13
    unrelated = "Pregunta ciega corta sin solapamiento"

    blind_dir = tmp_path / "tok_blind"
    meta = _pack(blind_dir, [blind_question, unrelated])
    anti = meta["anti_contamination"]
    assert anti["extra_eval_texts_count"] == 2
    assert anti["extra_eval_indexed_ngrams"] == 1
    assert anti["indexed_eval_ngrams"] == base["anti_contamination"]["indexed_eval_ngrams"] + 1
    assert (
        anti["dropped_train_ngram_overlap"]
        == base["anti_contamination"]["dropped_train_ngram_overlap"] + 1
    )
    assert anti["dropped_train_exact_overlap"] == base["anti_contamination"][
        "dropped_train_exact_overlap"
    ]
    assert anti["verified_remaining_overlap"] == 0
    assert meta["splits"]["train"]["docs_es"] == base["splits"]["train"]["docs_es"] - 1
    assert meta["splits"]["train"]["docs_en"] == base["splits"]["train"]["docs_en"]
    assert marker not in _decode(blind_dir / "train.bin")
    # val/test no dependen de los textos externos: mismos binarios que la corrida base.
    for split in ("val_es", "test_es", "val_en", "test_en"):
        assert meta["splits"][split]["sha256"] == base["splits"][split]["sha256"]


@needs_data("datasketch", "fast_langdetect")
def test_pack_extra_eval_ngram_size_catches_short_blind_question(tmp_path: Path) -> None:
    es_docs, en_docs = _synthetic_bilingual_docs()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with gzip.open(raw_dir / "src_es.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in es_docs:
            fh.write(json.dumps({"text": doc, "source": "src_es", "lang": "es"}) + "\n")
    with gzip.open(raw_dir / "src_en.jsonl.gz", "wt", encoding="utf-8") as fh:
        for doc in en_docs:
            fh.write(json.dumps({"text": doc, "source": "src_en", "lang": "en"}) + "\n")
    cfg = _e2e_cfg(tmp_path, "jsonl_gz")
    assert cfg.dedup.decontam_ngram_size == 13
    process_raw_to_clean(cfg, raw_dir, cfg.processed_dir)
    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)

    def _pack(out: Path, extra: list[str] | None, size: int | None) -> dict[str, Any]:
        return pack_tokenized_dataset(
            cfg,
            cfg.processed_dir,
            out,
            tokenizer,
            seed=42,
            val_tokens_per_lang=200,
            test_tokens_per_lang=200,
            extra_eval_texts=extra,
            extra_eval_ngram_size=size,
        )

    def _decode(path: Path) -> str:
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        text = tokenizer.decode([int(x) for x in mm])
        del mm
        return text

    for bad in (4, 0, True, 8.0):
        with pytest.raises(ValueError, match="extra_eval_ngram_size"):
            _pack(tmp_path / "tok_bad", ["texto"], bad)  # type: ignore[arg-type]

    base_dir = tmp_path / "tok_base"
    base = _pack(base_dir, None, None)
    base_anti = base["anti_contamination"]
    # Sin textos externos, `meta.json` conserva exactamente las claves de v1.
    assert set(base_anti) == {
        "decontam_ngram_size",
        "decontam_index_stride",
        "indexed_eval_ngrams",
        "dropped_train_exact_overlap",
        "dropped_train_ngram_overlap",
        "verified_remaining_overlap",
    }
    # Un tamaño sin textos externos no altera nada.
    sized_no_texts = _pack(tmp_path / "tok_size_only", None, 8)
    assert sized_no_texts["anti_contamination"] == base_anti
    for split in ("train", "val_es", "test_es", "val_en", "test_en"):
        assert sized_no_texts["splits"][split]["sha256"] == base["splits"][split]["sha256"]

    base_train = _decode(base_dir / "train.bin")
    target_idx = next(idx for idx in range(29) if f"Informe {idx} publicado en" in base_train)
    marker = f"Informe {target_idx} publicado en"
    assert base_train.count(marker) == 1
    # Pregunta ciega corta: 8 palabras, única por el número del informe.
    blind_question = " ".join(es_docs[target_idx].split()[:8])
    assert len(blind_question.split()) == 8

    # Con los 13-gramas estándar la pregunta corta no genera ningún n-grama: no se detecta.
    std_dir = tmp_path / "tok_std"
    std = _pack(std_dir, [blind_question], None)
    std_anti = std["anti_contamination"]
    assert std_anti["extra_eval_ngram_size"] == 13
    assert std_anti["extra_eval_indexed_ngrams"] == 0
    assert std_anti["dropped_train_ngram_overlap"] == base_anti["dropped_train_ngram_overlap"]
    assert marker in _decode(std_dir / "train.bin")

    # Con 8-gramas se detecta y se descarta exactamente ese documento de train.
    short_dir = tmp_path / "tok_8"
    meta = _pack(short_dir, [blind_question], 8)
    anti = meta["anti_contamination"]
    assert anti["decontam_ngram_size"] == 13
    assert anti["extra_eval_ngram_size"] == 8
    assert anti["extra_eval_texts_count"] == 1
    assert anti["extra_eval_indexed_ngrams"] == 1
    assert anti["indexed_eval_ngrams"] == base_anti["indexed_eval_ngrams"] + 1
    assert anti["dropped_train_ngram_overlap"] == base_anti["dropped_train_ngram_overlap"] + 1
    assert anti["dropped_train_exact_overlap"] == base_anti["dropped_train_exact_overlap"]
    assert anti["verified_remaining_overlap"] == 0
    assert meta["splits"]["train"]["docs_es"] == base["splits"]["train"]["docs_es"] - 1
    assert meta["splits"]["train"]["docs_en"] == base["splits"]["train"]["docs_en"]
    assert marker not in _decode(short_dir / "train.bin")
    # val/test no cambian: siguen indexados con 13-gramas y salen idénticos.
    for split in ("val_es", "test_es", "val_en", "test_en"):
        assert meta["splits"][split]["sha256"] == base["splits"][split]["sha256"]


# --- Fase 18: dataset_v2 y cableado de scripts/build_dataset.py -------------------------

DATASET_V2_CFG_PATH = REPO_ROOT / "configs" / "data" / "dataset_v2.yaml"


def test_dataset_v2_config_loads_with_approved_sources() -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml", override_paths=(DATASET_V2_CFG_PATH,), env={}
    )
    dp = cfg.data_pipeline
    assert dp is not None
    assert dp.version == "v2"
    assert dp.storage_format == "parquet"
    assert dp.raw_retention_days == 30
    assert dp.dedup.verify_similarity == "exact"
    assert (dp.dedup.minhash_num_perm, dp.dedup.minhash_ngram_size) == (64, 5)
    assert dp.dedup.minhash_threshold == 0.80
    assert dp.dedup.decontam_ngram_size == 13
    assert (dp.val_tokens_per_lang, dp.test_tokens_per_lang) == (5_000_000, 5_000_000)
    assert dp.tokenizer_dir == Path("artifacts/tokenizer/ciryn_tok_v1")
    assert (dp.raw_dir, dp.processed_dir, dp.tokenized_dir) == (
        Path("data/raw/v2"),
        Path("data/processed/v2"),
        Path("data/tokenized/v2"),
    )

    assert [s.id for s in dp.sources] == [
        "fineweb2_hq_es",
        "hplt2_es",
        "wikipedia_es",
        "fineweb_edu_en",
        "wikipedia_en",
        "cosmopedia_v2_en",
    ]
    assert [s.language for s in dp.sources] == ["es"] * 3 + ["en"] * 3
    for src in dp.sources:
        assert src.revision is not None
        assert re.fullmatch(r"[0-9a-f]{40}", src.revision), src.id
        assert src.raw_target_mb >= src.clean_target_mb > 0
    # El acuerdo 55/45 es en tokens: MB entre los bytes/token medidos de CIRYN-Tok-v1.
    es_tok = sum(s.clean_target_mb for s in dp.sources if s.language == "es") / 4.09
    en_tok = sum(s.clean_target_mb for s in dp.sources if s.language == "en") / 3.92
    assert 100.0 * es_tok / (es_tok + en_tok) == pytest.approx(55.0, abs=1.0)
    # Puertas: revisión fija, tests de v1 (según su meta.json versionado) y suite ciega.
    v1_meta = json.loads(
        (REPO_ROOT / "experiments" / "EXP-03-20261128-001" / "meta.json").read_text("utf-8")
    )
    assert dp.require_revision is True
    assert dp.required_eval_sha256 == {
        f"v1/{name}.bin": v1_meta["splits"][name]["sha256"] for name in ("test_es", "test_en")
    }
    assert dp.blind_eval_seal == Path("configs/eval/blind_eval_v1.yaml")
    assert {s.id: s.pii_policy for s in dp.sources} == {
        "fineweb2_hq_es": "web",
        "hplt2_es": "web",
        "wikipedia_es": "curated",
        "fineweb_edu_en": "web",
        "wikipedia_en": "curated",
        "cosmopedia_v2_en": "curated",
    }


def _load_build_dataset_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "ciryn_build_dataset_script", REPO_ROOT / "scripts" / "build_dataset.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_dataset_help_does_not_crash(capsys: pytest.CaptureFixture[str]) -> None:
    # INC-030: un `%` sin escapar en una ayuda de argparse rompía `--help`.
    bd = _load_build_dataset_script()
    with pytest.raises(SystemExit) as exit_info:
        bd.main(["--help"])
    assert exit_info.value.code == 0
    assert "% de tokens ES" in capsys.readouterr().out


def test_load_extra_eval_texts_supports_every_format(tmp_path: Path) -> None:
    import yaml

    bd = _load_build_dataset_script()
    tok = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)

    docs = ["La ciudad de Arequipa está al pie del volcán Misti.", "The river flows north."]
    ids = [tok.encode(d, add_eos=True) for d in docs]
    bin_path = tmp_path / "test_es.bin"
    np.asarray([t for seq in ids for t in seq], dtype=np.uint16).tofile(bin_path)
    assert bd.load_extra_eval_texts([bin_path], tok) == docs

    suite = {"items": [{"id": "q1", "question": "¿Pregunta ciega uno?", "expected_answers": ["a"]}]}
    suite_path = tmp_path / "suite.yaml"
    dumped = yaml.safe_dump(suite, allow_unicode=True, sort_keys=False)
    suite_path.write_text(dumped, encoding="utf-8")
    json_path = tmp_path / "suite.json"
    json_path.write_text(json.dumps(suite, ensure_ascii=False), encoding="utf-8")
    expected_suite = ["¿Pregunta ciega uno?\na"]
    assert bd.load_extra_eval_texts([suite_path], tok) == expected_suite
    assert bd.load_extra_eval_texts([json_path], tok) == expected_suite

    txt = tmp_path / "extra.txt"
    txt.write_text("primera línea\n\n  segunda línea  \n", encoding="utf-8")
    assert bd.load_extra_eval_texts([txt], tok) == ["primera línea", "segunda línea"]

    rows = ['{"text": "uno"}', '"dos"', "", '{"text": "tres"}']
    jsonl = tmp_path / "extra.jsonl"
    jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")
    jsonl_gz = tmp_path / "extra.jsonl.gz"
    with gzip.open(jsonl_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
    assert bd.load_extra_eval_texts([jsonl], tok) == ["uno", "dos", "tres"]
    assert bd.load_extra_eval_texts([jsonl_gz], tok) == ["uno", "dos", "tres"]

    # Varios archivos se concatenan en el orden dado.
    assert bd.load_extra_eval_texts([txt, jsonl], tok) == [
        "primera línea", "segunda línea", "uno", "dos", "tres",
    ]


def test_load_extra_eval_texts_rejects_bad_inputs(tmp_path: Path) -> None:
    bd = _load_build_dataset_script()
    tok = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)

    with pytest.raises(FileNotFoundError):
        bd.load_extra_eval_texts([tmp_path / "missing.txt"], tok)
    other = tmp_path / "data.csv"
    other.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no soportado"):
        bd.load_extra_eval_texts([other], tok)
    empty = tmp_path / "empty.txt"
    empty.write_text("\n \n", encoding="utf-8")
    with pytest.raises(ValueError, match="ningún texto"):
        bd.load_extra_eval_texts([empty], tok)
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"otro": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        bd.load_extra_eval_texts([bad_jsonl], tok)


def test_check_lang_balance_tolerance_boundaries() -> None:
    bd = _load_build_dataset_script()
    inside = bd.check_lang_balance(57.5, 55.0, 3.0)
    assert inside["within_tolerance"] is True
    assert inside["deviation_pct"] == 2.5
    assert bd.check_lang_balance(52.0, 55.0, 3.0)["within_tolerance"] is True  # borde inferior
    assert bd.check_lang_balance(58.0, 55.0, 3.0)["within_tolerance"] is True  # borde superior
    outside = bd.check_lang_balance(58.01, 55.0, 3.0)
    assert outside["within_tolerance"] is False
    assert bd.check_lang_balance(51.9, 55.0, 3.0)["within_tolerance"] is False
    assert outside["target_es_pct"] == 55.0 and outside["tolerance_pct"] == 3.0


def _redirect_experiments(bd: Any, monkeypatch: pytest.MonkeyPatch, exp_root: Path) -> None:
    """Escribe los resúmenes en `exp_root` y no en `experiments/` del repositorio."""
    real_load = bd.load_project_config

    def load_config(*args: Any, **kwargs: Any) -> Any:
        cfg = real_load(*args, **kwargs)
        paths = cfg.paths.model_copy(update={"experiments_dir": exp_root})
        return cfg.model_copy(update={"paths": paths})

    monkeypatch.setattr(bd, "load_project_config", load_config)


class _BuildRun:
    """Entorno de `scripts/build_dataset.py:main` con las etapas pesadas sustituidas."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, es_pct: float) -> None:
        import yaml

        self.bd = _load_build_dataset_script()
        self.raw_dir = tmp_path / "raw"
        self.exp_root = tmp_path / "experiments"
        self.calls: dict[str, dict[str, Any]] = {}
        cfg_path = tmp_path / "pipeline.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "data_pipeline": {
                        "version": "vtest",
                        "tokenizer_dir": str(TOKENIZER_DIR),
                        "raw_dir": str(self.raw_dir),
                        "processed_dir": str(tmp_path / "processed"),
                        "tokenized_dir": str(tmp_path / "tokenized"),
                        "sources": [
                            _source_kwargs("src_es", "es", revision="a" * 40),
                            _source_kwargs("src_en", "en", revision="b" * 40),
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        self.cfg_path = cfg_path

        def ingest(*args: Any, **kwargs: Any) -> dict[str, Any]:
            self.calls["ingest"] = kwargs
            return {"summary": {}}

        def process(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, list[str]]]:
            return {"summary": {}}, {}

        def pack(*args: Any, **kwargs: Any) -> dict[str, Any]:
            self.calls["pack"] = kwargs
            return {
                "total_tokens_all_splits": 1000,
                "anti_contamination": {},
                "splits": {
                    "train": {
                        "tokens": 1000,
                        "es_token_share_pct": es_pct,
                        "en_token_share_pct": round(100.0 - es_pct, 2),
                    }
                },
            }

        _redirect_experiments(self.bd, monkeypatch, self.exp_root)
        monkeypatch.setattr(self.bd, "ingest_raw_sources", ingest)
        monkeypatch.setattr(self.bd, "process_raw_to_clean", process)
        monkeypatch.setattr(self.bd, "pack_tokenized_dataset", pack)

    def run(self, *flags: str) -> tuple[int, dict[str, Any]]:
        code = self.bd.main(["--config", str(self.cfg_path), "--experiment-id", "EXP-T", *flags])
        summary = json.loads((self.exp_root / "EXP-T" / "summary.json").read_text("utf-8"))
        return code, summary


def test_build_dataset_wires_require_revision_and_extra_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _BuildRun(tmp_path, monkeypatch, es_pct=55.0)

    # Por defecto no cambia el comportamiento de v1.
    code, summary = run.run()
    assert code == 0
    assert run.calls["ingest"]["require_revision"] is False
    assert run.calls["pack"]["extra_eval_texts"] is None
    assert run.calls["pack"]["extra_eval_ngram_size"] is None
    assert summary["extra_eval"] is None and summary["raw_purge"] is None

    extra = tmp_path / "private_extra.txt"
    extra.write_text("texto de evaluación uno\ntexto de evaluación dos\n", encoding="utf-8")
    capsys.readouterr()
    code, summary = run.run(
        "--require-revision", "--extra-eval-file", str(extra), "--extra-eval-ngram-size", "8"
    )
    assert code == 0
    assert run.calls["ingest"]["require_revision"] is True
    assert run.calls["pack"]["extra_eval_texts"] == [
        "texto de evaluación uno",
        "texto de evaluación dos",
    ]
    assert run.calls["pack"]["extra_eval_ngram_size"] == 8
    # El resumen solo guarda el nombre del archivo y el recuento, nunca ruta ni contenido.
    assert summary["extra_eval"] == {"files": ["private_extra.txt"], "texts": 2, "ngram_size": 8,
                                     "bin_stride": 1}
    assert str(tmp_path) not in json.dumps(summary["extra_eval"])
    assert "texto de evaluación" not in capsys.readouterr().out


def test_build_dataset_ngram_size_requires_extra_eval_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _BuildRun(tmp_path, monkeypatch, es_pct=55.0)
    with pytest.raises(SystemExit) as exc:
        run.run("--extra-eval-ngram-size", "8")
    assert exc.value.code == 2
    assert "ingest" not in run.calls


@pytest.mark.parametrize(
    ("es_pct", "strict", "exit_code", "within"),
    [
        (56.5, True, 0, True),
        (58.0, True, 0, True),
        (60.5, False, 0, False),
        (60.5, True, 1, False),
        (49.0, True, 1, False),
    ],
)
def test_build_dataset_lang_balance_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    es_pct: float,
    strict: bool,
    exit_code: int,
    within: bool,
) -> None:
    run = _BuildRun(tmp_path, monkeypatch, es_pct=es_pct)
    code, summary = run.run(*(["--strict-lang-balance"] if strict else []))
    assert code == exit_code
    check = summary["lang_balance_check"]  # siempre se registra, también al fallar
    assert check["within_tolerance"] is within
    assert check["es_token_share_pct"] == es_pct
    assert (check["target_es_pct"], check["tolerance_pct"]) == (55.0, 3.0)

    custom_code, custom = run.run(
        "--strict-lang-balance", "--target-es-pct", "60", "--lang-tolerance-pct", "1"
    )
    assert custom["lang_balance_check"]["within_tolerance"] is (abs(es_pct - 60.0) <= 1.0)
    assert custom_code == (0 if abs(es_pct - 60.0) <= 1.0 else 1)


# --- Fase 18: retención real, caché de shards y puertas previas a la descarga ------------


@needs_data("datasketch", "fast_langdetect", "pyarrow")
@pytest.mark.parametrize(("age_days", "purged"), [(31, True), (10, False)])
def test_purge_expired_raw_after_real_reuse_keeps_original_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_datasets: _FakeDatasets,
    age_days: int,
    purged: bool,
) -> None:
    """`main` completo con ingesta, limpieza y empaquetado reales; solo se simula la red."""
    from datetime import datetime, timedelta

    import yaml

    es_docs, en_docs = _synthetic_bilingual_docs()
    fake_datasets.texts_by_repo = {"org/src_es": es_docs, "org/src_en": en_docs}
    cfg = _e2e_cfg(tmp_path, "parquet").model_copy(update={"raw_retention_days": 30})
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"data_pipeline": cfg.model_dump(mode="json")}), encoding="utf-8"
    )
    bd = _load_build_dataset_script()
    _redirect_experiments(bd, monkeypatch, tmp_path / "experiments")
    argv = ["--config", str(cfg_path), "--experiment-id", "EXP-T"]

    assert bd.main(argv) == 0
    assert len(fake_datasets.calls) == 2
    shards = [cfg.raw_dir / "src_es.parquet", cfg.raw_dir / "src_en.parquet"]
    assert all(s.is_file() for s in shards)

    # Envejecer el manifiesto real, como si la primera ingesta fuera de hace `age_days`.
    manifest_path = cfg.raw_dir / "raw_manifest.json"
    aged = json.loads(manifest_path.read_text("utf-8"))
    created = datetime.fromisoformat(aged["created_at"]) - timedelta(days=age_days)
    expires = created + timedelta(days=30)
    aged["created_at"] = created.isoformat()
    aged["retention_policy"]["expires_at"] = expires.isoformat()
    manifest_path.write_text(json.dumps(aged), encoding="utf-8")

    # Sin la opción no se borra nada, aunque haya vencido.
    assert bd.main(argv) == 0
    assert all(s.is_file() for s in shards)

    assert bd.main([*argv, "--purge-expired-raw"]) == 0
    assert len(fake_datasets.calls) == 2  # se reutilizaron los shards: nada se descargó
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["created_at"] == created.isoformat()
    assert manifest["retention_policy"]["expires_at"] == expires.isoformat()
    assert [s.exists() for s in shards] == [not purged] * 2

    summary = json.loads((tmp_path / "experiments/EXP-T/summary.json").read_text("utf-8"))
    report = summary["raw_purge"]
    assert report["expired"] is purged
    assert report["purged_files"] == (["src_es.parquet", "src_en.parquet"] if purged else [])
    assert "raw_dir" not in report  # el resumen no lleva rutas locales
    assert ("purged_at" in manifest["retention_policy"]) is purged


def _age_manifest(raw_dir: Path, days: int) -> tuple[str, str]:
    from datetime import datetime, timedelta

    path = raw_dir / "raw_manifest.json"
    data = json.loads(path.read_text("utf-8"))
    created = datetime.fromisoformat(data["created_at"]) - timedelta(days=days)
    expires = created + timedelta(days=data["retention_policy"]["retention_days"])
    data["created_at"] = created.isoformat()
    data["retention_policy"]["expires_at"] = expires.isoformat()
    path.write_text(json.dumps(data), encoding="utf-8")
    return created.isoformat(), expires.isoformat()


def test_retention_dates_with_partial_reuse_full_reingest_and_new_term(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from datetime import datetime, timedelta

    from ciryn.data.ingest import ingest_raw_sources

    cfg = _retention_cfg(30)
    ingest_raw_sources(cfg, tmp_path)
    created, expires = _age_manifest(tmp_path, 40)

    # Falta un shard: se descarga ese, pero el reutilizado no gana plazo.
    (tmp_path / "src_en.jsonl.gz").unlink()
    partial = ingest_raw_sources(cfg, tmp_path)
    assert [c[0] for c in fake_datasets.calls[2:]] == ["org/src_en"]
    assert partial["created_at"] == created
    assert partial["retention_policy"]["expires_at"] == expires

    # Otro plazo: se recalcula desde la fecha original, no desde hoy.
    shorter = ingest_raw_sources(_retention_cfg(7), tmp_path)
    assert shorter["retention_policy"] == {
        "retention_days": 7,
        "expires_at": (datetime.fromisoformat(created) + timedelta(days=7)).isoformat(),
    }

    # Con todo descargado de nuevo, el plazo sí empieza otra vez.
    fresh = ingest_raw_sources(cfg, tmp_path, reuse_existing=False)
    assert datetime.fromisoformat(fresh["created_at"]) > datetime.fromisoformat(expires)


@pytest.mark.parametrize(
    "change",
    [
        {"raw_target_mb": 2.0},
        {"shard_num": 2},
        {"shard_num": 2, "shard_index": 1},
        {"skip_rows": 1},
    ],
)
def test_changed_selection_or_target_invalidates_cached_shard(
    tmp_path: Path,
    fake_datasets: _FakeDatasets,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, int | float],
) -> None:
    from ciryn.data.ingest import ingest_raw_sources

    class _Stream(list[dict[str, str]]):
        def shard(self, *, num_shards: int, index: int) -> _Stream:
            return _Stream(self[index::num_shards])

    real_load = fake_datasets.load_dataset
    monkeypatch.setattr(
        fake_datasets, "load_dataset", lambda repo, **kw: _Stream(real_load(repo, **kw))
    )
    base = _ingest_cfg(revision_es="a" * 40, revision_en="b" * 40)
    ingest_raw_sources(base, tmp_path)
    changed = base.model_copy(
        update={"sources": (base.sources[0].model_copy(update=change), base.sources[1])}
    )
    manifest = ingest_raw_sources(changed, tmp_path)
    assert [c[0] for c in fake_datasets.calls[2:]] == ["org/src_es"]
    entry = manifest["sources"][0]
    assert {k: entry[k] for k in change} == change
    # Sin más cambios, el shard nuevo sí se reutiliza.
    ingest_raw_sources(changed, tmp_path)
    assert len(fake_datasets.calls) == 3


def test_legacy_manifest_without_target_is_reused_only_if_volume_was_reached(
    tmp_path: Path, fake_datasets: _FakeDatasets
) -> None:
    from ciryn.data.ingest import ingest_raw_sources

    fake_datasets.texts_by_repo = {"org/src_es": ["x" * (1024 * 1024)]}  # alcanza 1 MB
    cfg = _ingest_cfg(revision_es=None, revision_en=None)
    ingest_raw_sources(cfg, tmp_path)
    path = tmp_path / "raw_manifest.json"
    data = json.loads(path.read_text("utf-8"))
    for entry in data["sources"]:
        del entry["raw_target_mb"]
    path.write_text(json.dumps(data), encoding="utf-8")
    ingest_raw_sources(cfg, tmp_path)
    assert [c[0] for c in fake_datasets.calls[2:]] == ["org/src_en"]  # quedó por debajo


@pytest.mark.parametrize(
    ("name", "content", "error"),
    [
        ("missing.txt", None, FileNotFoundError),
        ("suite.csv", "a,b\n", ValueError),
        ("bad.jsonl", '{"otro": 1}\n', ValueError),
        ("empty.txt", "\n", ValueError),
    ],
)
def test_build_dataset_rejects_bad_extra_eval_before_ingest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    content: str | None,
    error: type[Exception],
) -> None:
    run = _BuildRun(tmp_path, monkeypatch, es_pct=55.0)
    path = tmp_path / name
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(error):
        run.run("--extra-eval-file", str(path))
    assert run.calls == {}
    assert not run.exp_root.exists()


def test_real_dataset_v2_config_cannot_build_without_decontam_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _BuildRun(tmp_path, monkeypatch, es_pct=55.0)
    run.cfg_path = DATASET_V2_CFG_PATH
    with pytest.raises(ValueError, match=r"v1/test_es\.bin, v1/test_en\.bin, suite ciega"):
        run.run()
    # Un archivo con el nombre correcto y otro contenido (p. ej. el test de v2) no vale.
    impostor = tmp_path / "test_es.bin"
    tok = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    np.asarray(tok.encode("otro texto", add_eos=True), dtype=np.uint16).tofile(impostor)
    with pytest.raises(ValueError, match=r"v1/test_es\.bin"):
        run.run("--extra-eval-file", str(impostor))
    assert run.calls == {}
    assert not run.exp_root.exists()

    # El piloto explícito sigue exigiendo `revision` y deja constancia de lo omitido.
    code, summary = run.run("--allow-missing-decontam", "--mini-mb", "5")
    assert code == 0
    assert run.calls["ingest"]["require_revision"] is True
    assert len(summary["missing_decontam"]) == 3


def test_build_dataset_accepts_decontam_inputs_that_match_hashes_and_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    run = _BuildRun(tmp_path, monkeypatch, es_pct=55.0)
    tok = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    test_bin = tmp_path / "test_es.bin"
    ids = [t for d in ("Primer documento.", "Segundo.") for t in tok.encode(d, add_eos=True)]
    np.asarray(ids, dtype=np.uint16).tofile(test_bin)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump({"items": [{"id": "q", "question": "¿Uno?"}]}), encoding="utf-8"
    )
    seal = tmp_path / "seal.yaml"
    seal.write_text(
        yaml.safe_dump({"sha256": _sha256_of(suite), "item_count": 1}), encoding="utf-8"
    )
    raw_cfg = yaml.safe_load(run.cfg_path.read_text("utf-8"))
    raw_cfg["data_pipeline"].update(
        version="v2",
        require_revision=True,
        required_eval_sha256={"v1/test_es.bin": _sha256_of(test_bin)},
        blind_eval_seal=str(seal),
    )
    run.cfg_path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

    code, summary = run.run(
        "--extra-eval-file", str(test_bin), "--extra-eval-file", str(suite),
        "--extra-eval-bin-stride", "6", "--extra-eval-ngram-size", "8",
    )
    assert code == 0
    assert summary["missing_decontam"] == []
    # Paso largo y 13-gramas solo para el `.bin`; la suite ciega usa paso 1 y 8-gramas.
    assert run.calls["pack"]["extra_eval_stride"] == [6, 6, 1]
    assert run.calls["pack"]["extra_eval_ngram_size"] == [13, 13, 8]

    # Un byte distinto en la suite deja de coincidir con el sello.
    suite.write_text(suite.read_text("utf-8").replace("Uno", "Una"), encoding="utf-8")
    run.calls.clear()
    with pytest.raises(ValueError, match="suite ciega"):
        run.run("--extra-eval-file", str(test_bin), "--extra-eval-file", str(suite))
    assert run.calls == {}


def test_v2_schema_requires_guards() -> None:
    from pydantic import ValidationError

    sources = _ingest_cfg(revision_es="a" * 40, revision_en="b" * 40).sources
    with pytest.raises(ValidationError, match="dataset_v2 exige"):
        DataPipelineConfig(version="v2", sources=sources)


@needs_data("datasketch", "fast_langdetect")
def test_pack_extra_eval_stride_per_text(tmp_path: Path, fake_datasets: _FakeDatasets) -> None:
    es_docs, en_docs = _synthetic_bilingual_docs()
    fake_datasets.texts_by_repo = {"org/src_es": es_docs, "org/src_en": en_docs}
    cfg, _, _, base = _run_full_pipeline(tmp_path, "jsonl_gz")
    tokenizer = CIRYNTokenizer.from_dir(TOKENIZER_DIR, verify_checksum=True)
    mm = np.fromfile(cfg.tokenized_dir / "train.bin", dtype=np.uint16)
    train = tokenizer.decode(mm.tolist())
    in_train = [i for i in range(29) if f"Informe {i} publicado en" in train]
    long_text = es_docs[in_train[0]]
    # 14 palabras: dos 13-gramas; el que comparte con train es el segundo (posición 1).
    short_text = "Pregunta " + " ".join(es_docs[in_train[1]].split()[:13])

    def _pack(name: str, stride: int | list[int]) -> tuple[dict[str, Any], str]:
        out = tmp_path / name
        meta = pack_tokenized_dataset(
            cfg, cfg.processed_dir, out, tokenizer, seed=42,
            val_tokens_per_lang=200, test_tokens_per_lang=200,
            extra_eval_texts=[long_text, short_text], extra_eval_stride=stride,
        )
        ids = np.fromfile(out / "train.bin", dtype=np.uint16).tolist()
        return meta["anti_contamination"], tokenizer.decode(ids)

    long_marker = f"Informe {in_train[0]} publicado en"
    short_marker = f"Informe {in_train[1]} publicado en"
    n_long = len(long_text.split()) - 12
    base_drop = base["anti_contamination"]["dropped_train_ngram_overlap"]

    full, text = _pack("s1", 1)
    assert full["extra_eval_indexed_ngrams"] == n_long + 2
    assert long_marker not in text and short_marker not in text

    mixed, text = _pack("s6_1", [6, 1])
    assert mixed["extra_eval_indexed_ngrams"] == len(range(0, n_long, 6)) + 2
    assert mixed["extra_eval_strides"] == [1, 6]
    assert mixed["dropped_train_ngram_overlap"] == base_drop + 2
    assert long_marker not in text and short_marker not in text

    # Por qué los textos cortos van con 1: con paso 6 la pregunta corta se escapa.
    _, text = _pack("s6", 6)
    assert long_marker not in text and short_marker in text

    for bad in (0, -1, [6], [6, 0]):
        with pytest.raises(ValueError, match="extra_eval_stride"):
            _pack("bad", bad)

    # Mezcla de tamaños de n-grama por texto: el texto largo en 13-gramas y la pregunta corta en 8.
    short_9w = " ".join(es_docs[in_train[2]].split()[:9])
    short_9w_marker = f"Informe {in_train[2]} publicado en"
    # Un texto que comparte solo 8 palabras (no 13) con in_train[3] no cae si el largo usa 13.
    eight_only = " ".join(es_docs[in_train[3]].split()[:8]) + " texto totalmente distinto extra"
    eight_only_marker = f"Informe {in_train[3]} publicado en"
    mixed_n_out = tmp_path / "mixed_n"
    mixed_n_meta = pack_tokenized_dataset(
        cfg, cfg.processed_dir, mixed_n_out, tokenizer, seed=42,
        val_tokens_per_lang=200, test_tokens_per_lang=200,
        extra_eval_texts=[eight_only, short_9w],
        extra_eval_ngram_size=[13, 8],
        extra_eval_stride=[6, 1],
    )
    mixed_n_ids = np.fromfile(mixed_n_out / "train.bin", dtype=np.uint16).tolist()
    mixed_n_train = tokenizer.decode(mixed_n_ids)
    assert short_9w_marker not in mixed_n_train
    assert eight_only_marker in mixed_n_train
    assert mixed_n_meta["anti_contamination"]["extra_eval_ngram_size"] == [8, 13]
    for bad_n in ([13], [13, 4], [13, True]):
        with pytest.raises(ValueError, match="extra_eval_ngram_size"):
            pack_tokenized_dataset(
                cfg, cfg.processed_dir, tmp_path / "bad_n", tokenizer, seed=42,
                val_tokens_per_lang=200, test_tokens_per_lang=200,
                extra_eval_texts=[eight_only, short_9w],
                extra_eval_ngram_size=bad_n,
            )
