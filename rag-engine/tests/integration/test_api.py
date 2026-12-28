"""API integration: full offline roundtrip.

Runs the packaged FastAPI app against the *real* embedded Qdrant client
(no mocks) with local hash embeddings and the extractive local generator —
zero credentials, zero network. This is the pipeline-mechanics smoke test:
it proves ingest → index → retrieve → answer works, not semantic quality.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from rag_engine.api.app import create_app


@pytest.fixture()
def client():
    return TestClient(create_app())


@pytest.fixture()
def sample_doc(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    doc = uploads / "handbook.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. "
        "The fiscal year ends in December. "
        "The support team can be reached at support@example.com. " * 8,
        encoding="utf-8",
    )
    return doc


def test_health_endpoint_reports_storage(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in {"healthy", "degraded"}
    assert data["qdrant_connected"] is True  # embedded fallback counts
    assert data["storage_mode"] in {"embedded", "remote"}
    assert data["documents_indexed"] >= 0


def test_ingest_then_query_roundtrip(client, sample_doc):
    r = client.post(
        "/api/v1/documents/ingest",
        json={"pdf_path": str(sample_doc), "source_id": sample_doc.name},
    )
    assert r.status_code == 200, r.text
    assert r.json()["ingested"] >= 1

    q = client.post(
        "/api/v1/query",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    )
    assert q.status_code == 200, q.text
    data = q.json()
    assert data["num_contexts"] >= 1
    assert data["mode"] == "extractive"  # honestly labeled, not "model"
    assert "42" in data["answer"]
    assert data["sources"], "provenance must be attached"
    assert data["query_time_ms"] >= 0


def test_ingest_missing_file_is_404(client, tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))
    r = client.post(
        "/api/v1/documents/ingest",
        json={"pdf_path": str(tmp_path / "uploads" / "missing.pdf")},
    )
    assert r.status_code == 404


def test_ingest_rejects_path_traversal(client):
    r = client.post(
        "/api/v1/documents/ingest",
        json={"pdf_path": "../../etc/passwd"},
    )
    assert r.status_code == 400
    assert "escapes" in r.json()["detail"]


def test_ingest_unsupported_format_is_400(client, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    doc = uploads / "data.csv"
    doc.write_text("a,b", encoding="utf-8")
    r = client.post(
        "/api/v1/documents/ingest",
        json={"pdf_path": str(doc)},
    )
    assert r.status_code == 400


def test_query_validation_rejects_empty_question(client):
    r = client.post("/api/v1/query", json={"question": ""})
    assert r.status_code == 422


def test_duplicate_reingest_is_skipped(client, sample_doc):
    first = client.post(
        "/api/v1/documents/ingest", json={"pdf_path": str(sample_doc)}
    ).json()
    second = client.post(
        "/api/v1/documents/ingest", json={"pdf_path": str(sample_doc)}
    ).json()
    assert first["duplicate"] is False
    assert second["duplicate"] is True


def test_delete_document_excludes_from_retrieval(client, sample_doc):
    client.post("/api/v1/documents/ingest", json={"pdf_path": str(sample_doc)})
    listing = client.get("/api/v1/documents").json()["documents"]
    assert any(d["source_id"] == sample_doc.name for d in listing)

    deleted = client.delete(f"/api/v1/documents/{sample_doc.name}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] >= 1

    assert client.get(f"/api/v1/documents/{sample_doc.name}").status_code == 404
    q = client.post(
        "/api/v1/query",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    ).json()
    assert q["num_contexts"] == 0
