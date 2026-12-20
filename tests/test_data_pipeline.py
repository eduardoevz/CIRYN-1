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
    matches_language,
    pack_tokenized_dataset,
    process_raw_to_clean,
)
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
