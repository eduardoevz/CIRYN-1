"""Pruebas unitarias e integración del Mini-RAG local SQLite FTS5/BM25 (Fase 15)."""

from __future__ import annotations

from pathlib import Path

from ciryn.inference.chat_manager import RAG_CONTEXT_OPEN_ES, ChatTurn
from ciryn.rag import (
    LocalRAGRetriever,
    LocalRAGStore,
    RAGDocument,
    build_fts5_match_query,
    extract_clean_wikipedia_lead,
    extract_query_terms,
    load_user_docs_directory,
    should_skip_retrieval,
)
from ciryn.tokenizer.wrapper import CIRYNTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"


def test_normalizer_diacritics_skip_and_fts5_sanitization() -> None:
    terms_es = extract_query_terms("¿Cuál es la capital de España y Japón?", language="es")
    assert terms_es == ["capital", "espana", "japon"]

    terms_en = extract_query_terms("What is the chemical formula of water?", language="en")
    assert terms_en == ["chemical", "formula", "water"]

    assert should_skip_retrieval("Hola, ¿cómo estás?") == "greeting_or_casual"
    assert should_skip_retrieval("Hello") == "greeting_or_casual"
    assert should_skip_retrieval("Responde exclusivamente en inglés: ¿qué hora es?") == (
        "language_switch_directive"
    )
    assert should_skip_retrieval("Switch to Spanish now and name two animals.") == (
        "language_switch_directive"
    )
    assert should_skip_retrieval("Hola, mi color favorito es el azul.") == "personal_memory_turn"
    assert (
        should_skip_retrieval(f"{RAG_CONTEXT_OPEN_ES}\nDato.\n[/Contexto local]\n\nPregunta: X")
        == "already_has_context"
    )
    assert should_skip_retrieval("¿Cuál es la capital de Francia?") is None

    # Sanitización estricta contra sintaxis FTS5 e inyección
    malicious = build_fts5_match_query(
        ['"francia" OR NOT *', "'; DROP TABLE documents;--", "parís:^10"]
    )
    assert "DROP" not in malicious or '"' in malicious
    assert "*" not in malicious
    assert ":" not in malicious
    assert "^" not in malicious
    assert ";" not in malicious


def test_sqlite_fts5_store_ranking_budget_and_fuzzing(tmp_path: Path) -> None:
    tokenizer = CIRYNTokenizer.from_dir(TOK_DIR)
    docs = [
        RAGDocument(
            doc_id="ref_es_francia",
            title="Francia",
            body="Francia es un país soberano de Europa Occidental cuya capital es París.",
            language="es",
            source_name="CIRYN Reference",
            source_uri="ciryn://reference/es/francia",
            license="Public Domain / CIRYN-1",
            priority=1.35,
        ),
        RAGDocument(
            doc_id="ref_es_agua",
            title="Agua",
            body="El agua es una sustancia líquida cuya fórmula química es H2O.",
            language="es",
            source_name="CIRYN Reference",
            source_uri="ciryn://reference/es/agua",
            license="Public Domain / CIRYN-1",
            priority=1.35,
        ),
        RAGDocument(
            doc_id="ref_en_water",
            title="Water",
            body="Water is a chemical compound whose chemical formula is H2O.",
            language="en",
            source_name="CIRYN Reference",
            source_uri="ciryn://reference/en/water",
            license="Public Domain / CIRYN-1",
            priority=1.35,
        ),
        RAGDocument(
            doc_id="ref_en_long",
            title="Jupiter",
            body=(
                "Jupiter is the largest planet in our solar system and the fifth planet from "
                "the Sun. " + ("It is a massive gas giant with dozens of moons. " * 25)
            ),
            language="en",
            source_name="CIRYN Reference",
            source_uri="ciryn://reference/en/jupiter",
            license="Public Domain / CIRYN-1",
            priority=1.35,
        ),
    ]
    db_path = tmp_path / "test_kb.sqlite"
    store = LocalRAGStore.build_atomic(db_path, docs, metadata={"kb_version": "test"})
    assert store.exists
    st = store.stats()
    assert st["document_count"] == 4
    assert st["meta"]["kb_version"] == "test"

    retriever = LocalRAGRetriever(
        store,
        tokenizer,
        top_k=2,
        max_context_tokens=64,
        min_score=1.5,
        min_term_coverage=0.5,
    )

    # 1) Búsqueda exacta en español insensible a tildes
    res_fr = retriever.retrieve("¿Cuál es la capital de Francia?", language="es")
    assert res_fr.has_context
    assert res_fr.sources[0].title == "Francia"
    assert "París" in res_fr.context_text
    assert res_fr.assistant_prefix("es") == "Según el contexto:"
    assert res_fr.assistant_prefix("en") == "Based on the context:"
    assert res_fr.retrieval_ms < 250.0

    # 2) Presupuesto estricto de tokens <= max_context_tokens (64)
    res_jup = retriever.retrieve("What is the largest planet in our solar system?", language="en")
    assert res_jup.has_context
    assert res_jup.sources[0].title == "Jupiter"
    assert len(tokenizer.encode(res_jup.context_text)) <= 64

    # 3) Rechazo de saludos y entidades ficticias sin ruido
    res_hi = retriever.retrieve("Hola, ¿cómo estás?", language="es")
    assert not res_hi.has_context
    assert res_hi.sources == ()

    res_fict = retriever.retrieve(
        "¿Cuál es el teléfono del alcalde de la ciudad imaginaria de Brontoval?",
        language="es",
    )
    assert not res_fict.has_context

    # 3b) Consistencia temporal de años de 4 dígitos (no devolver fichas de otro año)
    res_year = retriever.retrieve(
        "What is the capital of France in 2042?",
        language="en",
    )
    assert not res_year.has_context

    # 4) Fuzzing de consultas con operadores y caracteres especiales FTS5 sin excepción SQL
    for hostile in [
        '¿"Francia" OR NOT * (capital)?:^10',
        "'; DROP TABLE documents; --",
        "*** ::: ((( ))) ---",
        "NEAR/3 AND OR NOT",
    ]:
        res_fuzz = retriever.retrieve(hostile, language="es")
        assert isinstance(res_fuzz.retrieval_ms, float)

    # 5) augment_turns envuelve únicamente el último turno de usuario con la plantilla de Fase 14
    turns = [
        ChatTurn(role="user", content="Hola"),
        ChatTurn(role="assistant", content="¡Hola!"),
        ChatTurn(role="user", content="¿Cuál es la fórmula química del agua?"),
    ]
    aug_turns, aug_res = retriever.augment_turns(turns, language="es")
    assert aug_res.has_context
    assert aug_turns[0].content == "Hola"
    assert RAG_CONTEXT_OPEN_ES in aug_turns[-1].content
    assert "H2O" in aug_turns[-1].content


def test_user_docs_ingestion_and_wikipedia_lead_cleaning(tmp_path: Path) -> None:
    tokenizer = CIRYNTokenizer.from_dir(TOK_DIR)
    user_dir = tmp_path / "user_docs"
    user_dir.mkdir()
    (user_dir / "proyecto_orion.md").write_text(
        "# Proyecto Orión\n\n"
        "El satélite experimental Orión-42 tiene sede operativa en Guadalajara y utiliza "
        "paneles solares de alta eficiencia.\n",
        encoding="utf-8",
    )
    docs = load_user_docs_directory(user_dir, tokenizer, default_language="es")
    assert len(docs) == 1
    assert docs[0].source_name == "User Document"

    db_path = tmp_path / "user_kb.sqlite"
    store = LocalRAGStore(db_path)
    inserted = store.replace_source_documents("User Document", docs)
    assert inserted == 1

    retriever = LocalRAGRetriever(store, tokenizer, top_k=2, max_context_tokens=120)
    res = retriever.retrieve("¿Dónde tiene su sede operativa el satélite Orión-42?", language="es")
    assert res.has_context
    assert "Guadalajara" in res.context_text

    # Limpieza de cabeceras de Wikipedia
    lead = extract_clean_wikipedia_lead(
        "Andorra",
        "Andorra (; ) es un micro-Estado soberano sin litoral en Europa. "
        "Su capital es Andorra la Vieja. Limita con España y Francia.",
        max_chars=240,
    )
    assert lead is not None
    assert "(; )" not in lead
    assert "Andorra la Vieja" in lead
    assert extract_clean_wikipedia_lead("Categoría:Países", "Lista larga de países.") is None


def test_kb_integrity_distinguishes_stale_manifest_from_corruption() -> None:
    """L2 (Fase 16): una única fuente de verdad separa manifiesto obsoleto de archivo corrupto."""
    import json

    from ciryn.utils.integrity import KBStatus, classify_kb_integrity

    good, old, bad = "a" * 64, "b" * 64, "c" * 64
    assert classify_kb_integrity(good, canonical_sha256=good, local_manifest_sha256=good) is (
        KBStatus.OK
    )
    # Coincide con la fuente canónica pero el manifiesto local quedó obsoleto.
    assert classify_kb_integrity(good, canonical_sha256=good, local_manifest_sha256=old) is (
        KBStatus.MANIFEST_STALE
    )
    # Discrepa y el zip no se verificó contra SHA256SUMS: no se puede descartar corrupción.
    assert classify_kb_integrity(bad, canonical_sha256=good) is KBStatus.CORRUPT
    # Discrepa pero el zip verificó contra SHA256SUMS: el manifiesto es el obsoleto.
    assert classify_kb_integrity(bad, canonical_sha256=good, transport_verified=True) is (
        KBStatus.MANIFEST_STALE
    )
    assert classify_kb_integrity(good, canonical_sha256=None) is KBStatus.UNVERIFIABLE

    # El hash versionado del manifiesto coincide con el certificado en la evaluación final.
    root = Path(__file__).resolve().parent.parent / "experiments"
    manifest = json.loads((root / "EXP-15-RAG-INDEX-001/kb_manifest_ciryn_kb_v1.json").read_text())
    final = json.loads((root / "EXP-15-EVAL-V1_1-FINAL/summary.json").read_text())
    assert manifest["db_sha256"] == final["rag_kb"]["db_sha256"]
