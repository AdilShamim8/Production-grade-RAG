"""Embeddings: deterministic local provider, guarded remote providers."""

from __future__ import annotations

import pytest

from rag_engine.core.embeddings import embed_query, embed_texts, hash_embedding


def test_local_embedding_deterministic():
    a = hash_embedding("same text", 64)
    b = hash_embedding("same text", 64)
    assert a == b


def test_local_embedding_correct_dimension():
    for dim in (64, 768, 3072):
        assert len(hash_embedding("x", dim)) == dim


def test_local_embedding_varies_by_text():
    assert hash_embedding("alpha", 64) != hash_embedding("beta", 64)


def test_local_embedding_values_bounded():
    vec = hash_embedding("bounded", 256)
    assert all(-1.0 <= v <= 1.0 for v in vec)


def test_embed_texts_local_roundtrip(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("EMBED_DIM", "64")
    vecs = embed_texts(["hello world", "another text"])
    assert len(vecs) == 2
    assert all(len(v) == 64 for v in vecs)


def test_embed_texts_empty_input(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    assert embed_texts([]) == []


def test_embed_query_single_vector(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("EMBED_DIM", "32")
    vec = embed_query("what is the budget?")
    assert isinstance(vec, list)
    assert len(vec) == 32


def test_openai_requires_key(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embed_texts(["x"])


def test_unsupported_provider(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "nonsense")
    # The Settings validator rejects the provider before routing (pydantic
    # ValidationError is a ValueError subclass).
    with pytest.raises(ValueError):
        embed_texts(["x"])


def test_ollama_degrades_per_text_to_hash(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "ollama")
    monkeypatch.setenv("EMBED_DIM", "64")

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embedding": [0.1] * 64}

    def fake_post(url, **kwargs):
        if "unreachable" in url:
            raise RuntimeError("connection refused")
        return FakeResponse()

    monkeypatch.setattr("rag_engine.core.embeddings.requests.post", fake_post)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://unreachable")

    vecs = embed_texts(["alpha", "beta"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    # When the server fails, every text degrades to the deterministic hash.
    assert vecs[0] == hash_embedding("alpha", 64)
