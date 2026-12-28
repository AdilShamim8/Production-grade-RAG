"""Root API lifecycle: confined ingest, duplicate-safety, deletion, labels."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")


def test_ingest_then_query_roundtrip(client, sample_doc):
    r = client.post(
        "/api/local-ingest", json={"pdf_path": str(sample_doc)}
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ingested"] >= 1
    assert data["duplicate"] is False
    assert data["content_hash"]

    q = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    )
    assert q.status_code == 200
    body = q.json()
    assert body["num_contexts"] >= 1
    assert body["mode"] == "extractive"  # local provider — honestly labeled
    assert "42" in body["answer"]
    assert body["sources"]


def test_duplicate_reingest_is_detected(client, sample_doc):
    first = client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)}).json()
    second = client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)}).json()
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert second["ingested"] == first["ingested"]


def test_replacement_replaces_and_deletes_stale(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    sample_doc.write_text(
        "The quarterly budget is 99 million dollars. " * 10, encoding="utf-8"
    )
    replaced = client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)}).json()
    assert replaced["replaced"] is True
    assert replaced["duplicate"] is False

    # Old content must not leak from the index.
    joined = " ".join(c for c in _all_contexts(client, "support email"))
    assert "support@example.com" not in joined


def _all_contexts(client, question: str) -> list[str]:
    from rag_engine.core.embeddings import embed_query

    from vector_db import get_qdrant_storage

    found = get_qdrant_storage().search(embed_query(question), top_k=20)
    return found["contexts"]


def test_delete_document_removes_from_retrieval(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})

    listing = client.get("/api/documents").json()["documents"]
    assert any(d["source_id"] == sample_doc.name for d in listing)

    single = client.get(f"/api/documents/{sample_doc.name}")
    assert single.status_code == 200
    assert single.json()["chunks"] >= 1

    deleted = client.delete(f"/api/documents/{sample_doc.name}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] >= 1

    # Deletion is idempotent.
    again = client.delete(f"/api/documents/{sample_doc.name}")
    assert again.json()["deleted"] == 0

    assert client.get(f"/api/documents/{sample_doc.name}").status_code == 404

    # Deleted documents are excluded from retrieval.
    q = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 10},
    ).json()
    assert q["num_contexts"] == 0


def test_ingest_rejects_path_traversal(client):
    r = client.post("/api/local-ingest", json={"pdf_path": "../../etc/passwd"})
    assert r.status_code == 400
    assert "escapes" in r.json()["detail"]


def test_ingest_rejects_outside_absolute_path(client, sample_doc):
    r = client.post("/api/local-ingest", json={"pdf_path": "/etc/passwd"})
    assert r.status_code == 400


def test_ingest_missing_file_is_404(client, tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setenv("UPLOADS_DIR", str(uploads))
    r = client.post(
        "/api/local-ingest", json={"pdf_path": str(uploads / "missing.pdf")}
    )
    assert r.status_code == 404


def test_query_context_mode_is_extractive(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    r = client.post(
        "/api/local-query-context",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    )
    assert r.status_code == 200
    assert r.json()["mode"] == "extractive"
    assert "42" in r.json()["answer"]


def test_allowed_dirs_escape_hatch(client, sample_doc, monkeypatch):
    monkeypatch.setenv(
        "RAG_ALLOWED_INGEST_DIRS", str(sample_doc.parent.parent)
    )

    r = client.post(
        "/api/local-ingest", json={"pdf_path": str(sample_doc)}
    )
    assert r.status_code == 200
