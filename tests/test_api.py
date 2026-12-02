"""Pruebas de integración de la API local FastAPI de CIRYN-1 (Fase 09)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from ciryn.api import create_app
from ciryn.config import InferenceConfig, ModelConfig
from ciryn.inference import CIRYNGenerator, LoadedReleaseInfo
from ciryn.model import CIRYNTransformer
from ciryn.rag import LocalRAGRetriever, LocalRAGStore, RAGDocument
from ciryn.tokenizer import CIRYNTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = REPO_ROOT / "artifacts" / "tokenizer" / "ciryn_tok_v1"


def _build_test_client(
    *,
    rag_db_path: Path | None = None,
    rag_retriever: LocalRAGRetriever | None = None,
) -> TestClient:
    torch.manual_seed(11)
    tok = CIRYNTokenizer.from_dir(TOK_DIR, verify_checksum=True)
    mcfg = ModelConfig(
        name="CIRYN-1-APITiny",
        vocab_size=16384,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        max_seq_len=128,
        dropout=0.0,
    )
    model = CIRYNTransformer(mcfg)
    model.eval()
    info = LoadedReleaseInfo(
        release_version="CIRYN-1-small-v0.6.1-sft-test",
        stage="sft",
        model_name=mcfg.name,
        parameters=mcfg.expected_parameters(),
        max_seq_len=mcfg.max_seq_len,
        vocab_size=mcfg.vocab_size,
        model_sha256="a" * 64,
        model_size_bytes=42492128,
        tokenizer_version="CIRYN-Tok-v1",
        tokenizer_sha256="b" * 64,
        release_dir="memory",
        load_seconds=0.05,
        device="cpu",
        dtype="float32",
        num_threads=2,
    )
    infer_cfg = InferenceConfig(
        max_new_tokens=24,
        no_repeat_ngram_size=4,
        max_messages_per_request=6,
        max_message_chars=500,
        rag_db_path=rag_db_path or Path("data/rag/__nonexistent_test_kb__.sqlite"),
    )
    gen = CIRYNGenerator(
        model,
        tok,
        info,
        system_prompt_es=infer_cfg.system_prompt_es,
        system_prompt_en=infer_cfg.system_prompt_en,
    )
    app = create_app(
        infer_cfg=infer_cfg,
        generator=gen,
        rag_retriever=rag_retriever,
        repo_root=REPO_ROOT,
        num_threads=2,
    )
    return TestClient(app)


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    current_event = "message"
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif line == "" and data_lines:
            payload = json.loads("\n".join(data_lines))
            events.append((current_event, payload))
            current_event = "message"
            data_lines = []
    if data_lines:
        events.append((current_event, json.loads("\n".join(data_lines))))
    return events


def test_health_and_model_info_endpoints() -> None:
    with _build_test_client() as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_loaded"] is True
        assert h["release_version"] == "CIRYN-1-small-v0.6.1-sft-test"
        assert h["busy"] is False
        assert h["ram_rss_mb"] > 0

        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["release_version"] == "CIRYN-1-small-v0.6.1-sft-test"
        assert info["model_sha256"] == "a" * 64
        assert info["default_generation"]["no_repeat_ngram_size"] == 4
        assert 0.0 <= info["default_generation"]["min_p"] <= 1.0
        assert info["default_generation"]["use_prefix_cache"] is True
        assert "es" in info["supported_languages"] and "en" in info["supported_languages"]
        assert "CIRYN-1" in info["disclaimer_es"]


def test_chat_non_streaming_json_es_and_en() -> None:
    with _build_test_client() as client:
        payload = {
            "messages": [{"role": "user", "content": "Hola CIRYN-1"}],
            "language": "es",
            "stream": False,
            "max_new_tokens": 12,
            "temperature": 0.0,
            "seed": 42,
        }
        r1 = client.post("/v1/chat", json=payload)
        r2 = client.post("/v1/chat", json=payload)
        assert r1.status_code == 200
        d1 = r1.json()
        d2 = r2.json()
        assert d1["model_version"] == "CIRYN-1-small-v0.6.1-sft-test"
        assert d1["reply"] == d2["reply"]
        assert d1["finish_reason"] in {"im_end", "eos", "length"}
        assert d1["usage"]["generated_tokens"] >= 1
        assert d1["timing"]["tokens_per_sec"] > 0

        r_en = client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "Hello CIRYN-1"}],
                "language": "en",
                "stream": False,
                "max_new_tokens": 10,
                "temperature": 0.7,
                "seed": 7,
            },
        )
        assert r_en.status_code == 200
        assert r_en.json()["usage"]["prompt_tokens"] > 0


def test_chat_streaming_sse_events_and_headers() -> None:
    with _build_test_client() as client:
        with client.stream(
            "POST",
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "Prueba de streaming SSE"}],
                "language": "es",
                "stream": True,
                "max_new_tokens": 12,
                "temperature": 0.0,
                "seed": 42,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            assert resp.headers.get("x-accel-buffering") == "no"
            body = "".join(resp.iter_text())

        events = _parse_sse_events(body)
        assert len(events) >= 2
        event_names = [name for name, _ in events]
        assert event_names[-1] == "done"
        deltas = "".join(str(p.get("text", "")) for name, p in events if name == "delta")
        done_payload = events[-1][1]
        assert done_payload["reply"] == deltas.strip()
        assert done_payload["finish_reason"] in {"im_end", "eos", "length"}


def test_chat_validation_rejects_invalid_payloads() -> None:
    with _build_test_client() as client:
        # 1. Lista vacía
        assert client.post("/v1/chat", json={"messages": []}).status_code == 422
        # 2. Contenido en blanco
        resp_blank = client.post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "   "}]}
        )
        assert resp_blank.status_code == 422
        # 3. Último mensaje no es 'user'
        assert (
            client.post(
                "/v1/chat", json={"messages": [{"role": "assistant", "content": "Hola"}]}
            ).status_code
            == 422
        )
        # 4. Temperatura fuera de rango
        assert (
            client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Hola"}], "temperature": 3.5},
            ).status_code
            == 422
        )
        # 5. Campo extra no permitido
        assert (
            client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Hola"}], "unknown_field": 1},
            ).status_code
            == 422
        )
        # 6. Excede max_messages_per_request (=6 en config de prueba)
        too_many = [{"role": "user", "content": f"msg {i}"} for i in range(7)]
        assert client.post("/v1/chat", json={"messages": too_many}).status_code == 422
        # 7. Excede max_message_chars (=500 en config de prueba)
        assert (
            client.post(
                "/v1/chat", json={"messages": [{"role": "user", "content": "a" * 501}]}
            ).status_code
            == 422
        )
        # 8. min_p fuera de rango [0.0, 1.0]
        assert (
            client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Hola"}], "min_p": -0.1},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Hola"}], "min_p": 1.5},
            ).status_code
            == 422
        )
        # 9. min_p válido es aceptado junto a retrocompatibilidad sin min_p
        assert (
            client.post(
                "/v1/chat",
                json={
                    "messages": [{"role": "user", "content": "Hola"}],
                    "min_p": 0.08,
                    "temperature": 0.45,
                    "max_new_tokens": 8,
                    "seed": 42,
                },
            ).status_code
            == 200
        )


def test_concurrency_protection_returns_429() -> None:
    with _build_test_client() as client:
        lock: asyncio.Lock = client.app.state.runtime.lock  # type: ignore[attr-defined]
        # Simular una generación activa bloqueando el candado de concurrencia
        asyncio.run(lock.acquire())
        try:
            r_health = client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["busy"] is True

            r_busy = client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Hola"}], "max_new_tokens": 8},
            )
            assert r_busy.status_code == 429
            assert r_busy.headers.get("retry-after") == "2"
        finally:
            lock.release()


def test_api_stability_20_consecutive_requests() -> None:
    with _build_test_client() as client:
        for i in range(20):
            stream = (i % 2) == 1
            payload = {
                "messages": [{"role": "user", "content": f"Turno de estabilidad {i}"}],
                "language": "es" if i % 2 == 0 else "en",
                "stream": stream,
                "max_new_tokens": 8,
                "temperature": 0.7,
                "seed": 100 + i,
            }
            if not stream:
                resp = client.post("/v1/chat", json=payload)
                assert resp.status_code == 200
            else:
                with client.stream("POST", "/v1/chat", json=payload) as resp:
                    assert resp.status_code == 200
                    events = _parse_sse_events("".join(resp.iter_text()))
                    assert events[-1][0] == "done"

        assert client.get("/health").json()["busy"] is False


def test_chat_api_rag_json_sse_and_graceful_degradation(tmp_path: Path) -> None:
    tok = CIRYNTokenizer.from_dir(TOK_DIR, verify_checksum=True)
    db_path = tmp_path / "api_rag.sqlite"
    store = LocalRAGStore.build_atomic(
        db_path,
        [
            RAGDocument(
                doc_id="ref_fr",
                title="Francia",
                body="Francia es un país europeo cuya capital es París.",
                language="es",
                source_name="CIRYN Reference",
                source_uri="ciryn://reference/es/francia",
                license="Public Domain / CIRYN-1",
                priority=1.35,
            )
        ],
    )
    retriever = LocalRAGRetriever(store, tok, top_k=2, max_context_tokens=64)

    # 1) RAG ON en JSON y SSE emite citas antes de los deltas
    with _build_test_client(rag_retriever=retriever) as client:
        info = client.get("/model/info").json()
        assert info["rag"]["available"] is True
        assert info["rag"]["document_count"] == 1

        r_on = client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "¿Cuál es la capital de Francia?"}],
                "language": "es",
                "stream": False,
                "rag_enabled": True,
                "rag_top_k": 1,
                "max_new_tokens": 8,
                "temperature": 0.0,
            },
        )
        assert r_on.status_code == 200
        d_on = r_on.json()
        assert len(d_on["sources"]) == 1
        assert d_on["sources"][0]["title"] == "Francia"
        assert d_on["rag_retrieval_ms"] is not None

        # RAG OFF devuelve sources = []
        r_off = client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "¿Cuál es la capital de Francia?"}],
                "language": "es",
                "stream": False,
                "rag_enabled": False,
                "max_new_tokens": 8,
                "temperature": 0.0,
            },
        )
        assert r_off.status_code == 200
        assert r_off.json()["sources"] == []

        # SSE emite evento `sources` antes de `delta` y `done`
        with client.stream(
            "POST",
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "¿Cuál es la capital de Francia?"}],
                "language": "es",
                "stream": True,
                "rag_enabled": True,
                "max_new_tokens": 8,
                "temperature": 0.0,
            },
        ) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events("".join(resp.iter_text()))
        event_names = [name for name, _ in events]
        assert event_names[0] == "sources"
        assert event_names[-1] == "done"
        assert len(events[0][1]["sources"]) == 1  # type: ignore[arg-type]

    # 2) Degradación limpia cuando no existe base SQLite
    with _build_test_client(rag_db_path=tmp_path / "missing.sqlite") as client:
        info = client.get("/model/info").json()
        assert info["rag"]["available"] is False
        r = client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "¿Cuál es la capital de Francia?"}],
                "rag_enabled": True,
                "max_new_tokens": 8,
            },
        )
        assert r.status_code == 200
        assert r.json()["sources"] == []
