"""Config: importable without secrets, validated, env-driven."""

from __future__ import annotations

import pytest

from rag_engine.config import Settings, default_embed_dim, get_settings


def test_importable_without_secrets(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)  # ignore any .env
    assert settings.openai_api_key is None
    assert settings.llm_provider in {"openai", "gemini", "claude", "ollama", "local"}


def test_get_settings_reads_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    settings = get_settings()
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"


def test_invalid_llm_provider_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    with pytest.raises(Exception):
        Settings(_env_file=None)


def test_invalid_embed_provider_rejected(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "cohere")
    with pytest.raises(Exception):
        Settings(_env_file=None)


def test_overlap_must_be_less_than_chunk(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "500")
    with pytest.raises(Exception):
        Settings(_env_file=None)


def test_embed_dim_derived_from_provider(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.delenv("EMBED_DIM", raising=False)
    assert get_settings().effective_embed_dim == 3072
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    assert get_settings().effective_embed_dim == 768


def test_embed_dim_explicit_wins(monkeypatch):
    monkeypatch.setenv("EMBED_DIM", "1234")
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    assert get_settings().effective_embed_dim == 1234


def test_default_embed_dim_table():
    assert default_embed_dim("openai") == 3072
    for provider in ("gemini", "ollama", "local"):
        assert default_embed_dim(provider) == 768


def test_get_settings_is_fresh(monkeypatch):
    """Runtime .env updates must be honoured without restart (root-app flow)."""
    monkeypatch.setenv("LLM_PROVIDER", "local")
    assert get_settings().llm_provider == "local"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert get_settings().llm_provider == "ollama"
