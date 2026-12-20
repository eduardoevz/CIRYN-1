"""Pruebas unitarias e integración del pipeline de datos Fase 03 (fixtures sintéticos)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import unicodedata
from pathlib import Path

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


@needs_data("datasketch", "fast_langdetect")
def test_end_to_end_process_decontam_and_uint16_memmap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    tok_out_dir = tmp_path / "tokenized"
    raw_dir.mkdir()

    # Crear dos shards crudos sintéticos ES y EN con duplicados y PII intencionados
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

    with gzip.open(raw_dir / "src_es.jsonl.gz", "wt", encoding="utf-8") as fh:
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
            fh.write(json.dumps({"text": doc, "source": "src_es", "lang": "es"}) + "\n")
        # Inyectar duplicado exacto
        fh.write(json.dumps({"text": doc, "source": "src_es", "lang": "es"}) + "\n")

    with gzip.open(raw_dir / "src_en.jsonl.gz", "wt", encoding="utf-8") as fh:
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

    def load_dataset(self, repo: str, **kwargs: object) -> list[dict[str, str]]:
        self.calls.append((repo, dict(kwargs)))
        return [{"text": f"documento {i} de {repo}"} for i in range(5)]


@pytest.fixture
def fake_datasets(monkeypatch: pytest.MonkeyPatch) -> _FakeDatasets:
    fake = _FakeDatasets()
    monkeypatch.setattr(
        "ciryn.data.ingest.import_data_extra", lambda module, *, feature: fake
    )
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
