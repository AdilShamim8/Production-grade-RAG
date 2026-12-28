"""Parity: root app and packaged API under equivalent configuration.

The mission's architecture requirement: local and packaged execution
must produce compatible results when configured identically. Both apps
consume the same engine, so the same corpus, question and local
providers must yield the same evidence, the same answer, the same
honest mode label and the same citation structure.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")


@pytest.fixture()
def both_clients(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION", "parity_docs")
    monkeypatch.setenv("RAG_STATUS_FILE", str(tmp_path / "status.json"))

    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    doc = uploads / "handbook.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. "
        "The support email is support@example.com. " * 12,
        encoding="utf-8",
    )

    import rag_engine.core.vector_store as vs
    import rag_engine.core.rag_chain as rc

    vs._shared_store = None
    rc.rag_chain = None
    from fastapi.testclient import TestClient

    import main as root_app

    root_client = TestClient(root_app.app)
    assert root_client.post(
        "/api/local-ingest", json={"pdf_path": str(doc)}
    ).status_code == 200

    # Both apps consume the same engine and the same storage singleton:
    # an equivalent-configuration parity check is exactly one shared index.
    from rag_engine.api.app import create_app as create_engine_app

    engine_client = TestClient(create_engine_app())
    assert engine_client.post(
        "/api/v1/documents/ingest", json={"pdf_path": str(doc)}
    ).status_code == 200

    yield root_client, engine_client
    vs._shared_store = None
    rc.rag_chain = None


QUESTIONS = [
    "what is the quarterly budget?",
    "what is the support email?",
    "how tall is the eiffel tower?",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_equivalent_configuration_equivalent_results(both_clients, question):
    root_client, engine_client = both_clients

    root_body = root_client.post(
        "/api/local-query-ai", json={"question": question, "top_k": 5}
    ).json()
    engine_body = engine_client.post(
        "/api/v1/query", json={"question": question, "top_k": 5}
    ).json()

    assert root_body["num_contexts"] == engine_body["num_contexts"]
    assert root_body["mode"] == engine_body["mode"]
    assert root_body["answer"] == engine_body["answer"]
    assert [c["marker"] for c in root_body["citations"]] == [
        c["marker"] for c in engine_body["citations"]
    ]
    # Root keeps the legacy string source list; the packaged API returns
    # rich SourceDocuments. Compatible = same source identifiers.
    root_ids = [
        s if isinstance(s, str) else s.get("source") for s in root_body["sources"]
    ]
    engine_ids = [
        s.get("source") if isinstance(s, dict) else s for s in engine_body["sources"]
    ]
    assert root_ids == engine_ids


def test_both_apis_abstain_identically(both_clients):
    root_client, engine_client = both_clients
    root_body = root_client.post(
        "/api/local-query-ai", json={"question": "colorless green ideas?", "top_k": 3}
    ).json()
    engine_body = engine_client.post(
        "/api/v1/query", json={"question": "colorless green ideas?", "top_k": 3}
    ).json()
    assert root_body["answer"] == engine_body["answer"] == (
        "I don't know based on provided documents."
    )


def test_lifecycle_semantics_match(both_clients, tmp_path):
    root_client, engine_client = both_clients
    # Duplicate detection on both surfaces.
    doc = tmp_path / "uploads" / "handbook.txt"
    assert root_client.post(
        "/api/local-ingest", json={"pdf_path": str(doc)}
    ).json()["duplicate"] is True
    assert engine_client.post(
        "/api/v1/documents/ingest", json={"pdf_path": str(doc)}
    ).json()["duplicate"] is True

    # Deletion excludes from both surfaces' retrieval.
    assert root_client.delete(f"/api/documents/{doc.name}").json()["deleted"] >= 1
    assert engine_client.delete(f"/api/v1/documents/{doc.name}").json()["deleted"] == 0
    root_q = root_client.post(
        "/api/local-query-ai", json={"question": "what is the quarterly budget?", "top_k": 5}
    ).json()
    engine_q = engine_client.post(
        "/api/v1/query", json={"question": "what is the quarterly budget?", "top_k": 5}
    ).json()
    assert root_q["num_contexts"] == engine_q["num_contexts"] == 0
