"""Schemas: contracts and legacy compatibility."""

from __future__ import annotations

import pytest

from rag_engine.models.schemas import (
    IngestEvent,
    RAGChunkAndSrc,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
    RAQQueryResult,
)


def test_rag_chunk_and_src_optional_source():
    m = RAGChunkAndSrc(chunks=["a"])
    assert m.source_id is None
    m2 = RAGChunkAndSrc(chunks=["a"], source_id="s.pdf")
    assert m2.source_id == "s.pdf"


def test_rag_query_result_default_mode_is_model():
    r = RAGQueryResult(answer="ok", sources=["s"], num_contexts=1)
    assert r.mode == "model"
    assert r.degraded_reason is None


def test_raq_query_result_is_deprecated_alias():
    with pytest.warns(DeprecationWarning):
        legacy = RAQQueryResult(answer="ok", sources=[], num_contexts=0)
    assert isinstance(legacy, RAGQueryResult)


def test_ingest_event_defaults_source_from_path():
    e = IngestEvent(pdf_path="/uploads/x.pdf")
    assert e.source_id == "/uploads/x.pdf"
    e2 = IngestEvent(pdf_path="/uploads/x.pdf", source_id="x.pdf")
    assert e2.source_id == "x.pdf"


def test_upsert_result_defaults():
    r = RAGUpsertResult(ingested=5)
    assert r.duplicate is False
    assert r.source_id is None


def test_search_result_defaults():
    s = RAGSearchResult(contexts=["c"], sources=["s"])
    assert s.records == []
