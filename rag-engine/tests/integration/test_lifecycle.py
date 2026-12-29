"""Lifecycle against the real embedded Qdrant: ingest → replace → delete.

The full promise of the document lifecycle workstream, verified with no
mocks: duplicates are skipped, replacements remove stale fragments,
deleted documents are excluded from retrieval.
"""

from __future__ import annotations

import pytest

from rag_engine.core.documents import DocumentService
from rag_engine.core.embeddings import embed_query
from rag_engine.core.vector_store import get_qdrant_storage


@pytest.fixture()
def service():
    get_qdrant_storage()  # force embedded fallback init in tmp path
    return DocumentService()


@pytest.fixture()
def doc_path(tmp_path):
    doc = tmp_path / "handbook.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. "
        "The support email is support@example.com. "
        "The launch date is scheduled for March. " * 60,
        encoding="utf-8",
    )
    return doc


def test_full_lifecycle(service, doc_path):
    # 1. First ingest indexes the document.
    first = service.ingest_document(str(doc_path))
    assert first.ingested >= 1
    assert first.duplicate is False

    # 2. Re-ingesting identical bytes is detected and skipped.
    second = service.ingest_document(str(doc_path))
    assert second.duplicate is True
    assert second.ingested == first.ingested

    # 3. Replacement flow: the file at the same path changes (this is the
    #    realistic re-upload flow) — new points upserted, stale removed.
    doc_path.write_text(
        "The quarterly budget is 99 million dollars. " * 30, encoding="utf-8"
    )
    replaced = service.ingest_document(str(doc_path))
    assert replaced.replaced is True
    assert replaced.stale_deleted >= 1

    found = service.find_by_source(doc_path.name)
    assert found is not None
    assert found.chunks == replaced.ingested

    # 4. The index no longer leaks the old content.
    results = get_qdrant_storage().search(
        embed_query("support email launch date"), top_k=10
    )
    texts = " ".join(results["contexts"])
    assert "support@example.com" not in texts
    assert "99 million" in texts

    # 5. Deletion removes every point and is idempotent.
    assert service.delete_document(doc_path.name) == replaced.ingested
    assert service.delete_document(doc_path.name) == 0
    assert service.find_by_source(doc_path.name) is None

    # 6. Deleted documents are excluded from retrieval entirely.
    after = get_qdrant_storage().search(
        embed_query("quarterly budget"), top_k=10
    )
    assert after["contexts"] == []


def test_shrunken_document_replacement_leaves_no_stale(service, doc_path):
    first = service.ingest_document(str(doc_path))
    doc_path.write_text(
        "Much shorter replacement. " * 20, encoding="utf-8"
    )
    replaced = service.ingest_document(str(doc_path))
    assert replaced.ingested < first.ingested  # actually shrank
    count = get_qdrant_storage().count(source=doc_path.name)
    assert count == replaced.ingested  # exactly the new chunks remain


def test_two_documents_coexist(service, tmp_path):
    a = tmp_path / "alpha.txt"
    a.write_text("alpha project budget content " * 10, encoding="utf-8")
    b = tmp_path / "beta.txt"
    b.write_text("beta project launch content " * 10, encoding="utf-8")
    service.ingest_document(str(a))
    service.ingest_document(str(b))
    listing = {d.source_id: d.chunks for d in service.list_documents()}
    assert set(listing) == {"alpha.txt", "beta.txt"}
