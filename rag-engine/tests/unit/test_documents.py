"""Document lifecycle on fakes: duplicate detection, replacement, deletion."""

from __future__ import annotations

import pytest

from rag_engine.core.document_loader import Chunk
from rag_engine.core.documents import DocumentService
from rag_engine.core.vector_store import QdrantStorage, point_id
from tests.unit.test_vector_store import FakeClient


def _service(fake) -> DocumentService:
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    return DocumentService(storage=storage)


def _add_points(fake, source: str, texts: list[str]):
    from qdrant_client.models import PointStruct

    for i, t in enumerate(texts):
        fake.points.append(
            PointStruct(
                id=point_id(source, i),
                vector=[0.1, 0.2, 0.3],
                payload={
                    "source": source,
                    "text": t,
                    "page": 1,
                    "chunk_index": i,
                    "content_hash": "old",
                },
            )
        )


def test_ingest_chunks_upserts_and_cleans_stale(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    fake = FakeClient(existing=["docs"], dim=768)
    _add_points(fake, "doc.pdf", ["old0", "old1", "old2", "old3", "old4"])
    service = _service(fake)

    # Re-ingest a *shrunken* version: 2 chunks replace 5.
    outcome = service.ingest_chunks(
        [Chunk(text="new0", page=1, index=0), Chunk(text="new1", page=1, index=1)],
        source_id="doc.pdf",
        content_hash="new",
    )
    assert outcome.ingested == 2
    assert outcome.stale_deleted == 3  # indexes 2..4 removed (G-013)
    assert [p.payload["text"] for p in fake.points] == ["new0", "new1"]


def test_duplicate_content_skips_work(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    doc = tmp_path / "stable.txt"
    doc.write_text("same bytes " * 20, encoding="utf-8")

    fake = FakeClient(existing=["docs"], dim=768)
    _add_points(
        fake,
        "stable.txt",
        ["same bytes same bytes"],
    )
    # Make the stored hash match the file's real hash.
    from rag_engine.core.document_loader import compute_hash

    real_hash = compute_hash(doc.read_bytes())
    for p in fake.points:
        p.payload["content_hash"] = real_hash

    service = _service(fake)
    before = list(fake.points)
    outcome = service.ingest_document(str(doc))
    assert outcome.duplicate is True
    assert fake.points == before  # no writes, no duplicate vectors


def test_ingest_document_marks_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    fake = FakeClient(existing=["docs"], dim=768)
    _add_points(fake, "notes.txt", ["old content"])
    service = _service(fake)

    doc = tmp_path / "notes.txt"
    doc.write_text("completely different content " * 20, encoding="utf-8")
    outcome = service.ingest_document(str(doc))
    assert outcome.duplicate is False
    assert outcome.replaced is True
    assert outcome.content_hash


def test_delete_document_idempotent():
    fake = FakeClient(existing=["docs"], dim=768)
    _add_points(fake, "gone.pdf", ["a", "b"])
    service = _service(fake)
    assert service.delete_document("gone.pdf") == 2
    assert service.delete_document("gone.pdf") == 0
    assert fake.points == []


def test_find_and_list():
    fake = FakeClient(existing=["docs"], dim=768)
    _add_points(fake, "one.pdf", ["a", "b"])
    _add_points(fake, "two.pdf", ["c"])
    service = _service(fake)
    found = service.find_by_source("one.pdf")
    assert found is not None and found.chunks == 2
    assert service.find_by_source("nope.pdf") is None
    listed = {d.source_id: d.chunks for d in service.list_documents()}
    assert listed == {"one.pdf": 2, "two.pdf": 1}


def test_empty_chunks_rejected():
    fake = FakeClient(existing=["docs"], dim=768)
    service = _service(fake)
    with pytest.raises(Exception):
        service.ingest_chunks([], "x.pdf")
