"""Compatibility wrappers must keep every historical import working."""

from __future__ import annotations


def test_data_loader_contract():
    from data_loader import embed_texts, hash_embedding, load_and_chunk_pdf

    assert callable(embed_texts)
    assert callable(hash_embedding)
    assert callable(load_and_chunk_pdf)


def test_vector_db_contract():
    from vector_db import QdrantStorage, get_qdrant_storage

    assert callable(QdrantStorage)
    assert callable(get_qdrant_storage)


def test_custom_types_contract():
    import warnings

    from custom_types import (
        RAGChunkAndSrc,
        RAGQueryResult,
        RAGUpsertResult,
    )

    assert RAGChunkAndSrc(chunks=["a"]).source_id is None
    assert RAGUpsertResult(ingested=1).duplicate is False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # RAGQueryResult itself must not warn; only the typo alias does.
        RAGQueryResult(answer="a", sources=[], num_contexts=0)


def test_engine_bootstrap_prefers_installed(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "rag_engine", sys.modules["rag_engine"])
    import engine_bootstrap

    assert engine_bootstrap.ensure_engine_importable()
