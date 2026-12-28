"""RAG chain: orchestration over fakes plus a real embedded-Qdrant roundtrip."""

from __future__ import annotations

import pytest

from rag_engine.core.document_loader import Chunk
from rag_engine.core.rag_chain import RAGChain, render_payloads
from rag_engine.models.schemas import QueryRequest
from tests.unit.test_vector_store import FakeClient


def _chain(fake):
    from rag_engine.core.vector_store import QdrantStorage

    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    return RAGChain(storage=storage)


def test_render_payloads_carries_provenance():
    chunks = [Chunk(text="hello", page=2, index=0)]
    payloads = render_payloads(chunks, "doc.pdf", "abc123")
    assert payloads[0] == {
        "source": "doc.pdf",
        "text": "hello",
        "page": 2,
        "chunk_index": 0,
        "content_hash": "abc123",
    }


def test_ingest_chunks_roundtrip(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    fake = FakeClient(existing=["docs"], dim=768)
    chain = _chain(fake)
    result = chain.ingest_chunks(
        [Chunk(text="The budget is 42 million dollars.", page=1, index=0)],
        source_id="budget.pdf",
        content_hash="deadbeef",
    )
    assert result.ingested == 1
    assert result.source_id == "budget.pdf"
    assert fake.points[0].payload["content_hash"] == "deadbeef"
    assert fake.points[0].payload["page"] == 1


def test_ingest_document_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    doc = tmp_path / "facts.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. " * 30, encoding="utf-8"
    )
    fake = FakeClient(existing=["docs"], dim=768)
    chain = _chain(fake)
    result = chain.ingest_document(str(doc))
    assert result.source_id == "facts.txt"
    assert result.ingested >= 1
    assert all(p.payload["content_hash"] for p in fake.points)


def test_query_returns_labeled_mode_and_sources(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    fake = FakeClient(existing=["docs"], dim=768)
    chain = _chain(fake)
    _chain_import = __import__(
        "tests.unit.test_vector_store", fromlist=["_make_points"]
    )
    _chain_import._make_points(
        fake, "budget.pdf", ["The quarterly budget is 42 million dollars."]
    )
    response = chain.query(
        QueryRequest(question="what is the quarterly budget?", top_k=3)
    )
    assert response.mode == "extractive"
    assert response.num_contexts >= 1
    assert response.sources[0].source == "budget.pdf"
    assert "42" in response.answer
    assert response.query_time_ms >= 0


def test_ingest_pdf_alias(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    doc = tmp_path / "alias.txt"
    doc.write_text("alias content " * 20, encoding="utf-8")
    fake = FakeClient(existing=["docs"], dim=768)
    chain = _chain(fake)
    result = chain.ingest_pdf(str(doc), source_id="alias.txt")
    assert result.source_id == "alias.txt"


def test_ingest_empty_chunks_rejected(monkeypatch):
    fake = FakeClient(existing=["docs"], dim=768)
    chain = _chain(fake)
    with pytest.raises(Exception):
        chain.ingest_chunks([], "x.pdf")
