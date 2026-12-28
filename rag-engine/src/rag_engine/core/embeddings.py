"""Multi-provider embedding service.

Providers: openai, gemini, ollama, local.

Behavior contract (inherited from the root application and now enforced by
tests):

- ``local`` is a deterministic SHA-256 hash embedding: the same text always
  yields the same vector. It is *not* semantically meaningful; it exists so
  the whole pipeline runs with zero credentials (CI, offline dev, tests).
  Retrieval quality on this provider is lexical-by-accident only.
- ``ollama`` degrades per-text to the hash embedding when the server is
  unreachable (the pipeline continues; the caller is expected to surface
  the degradation).
- ``openai``/``gemini`` raise on failure — callers decide how to fail.

Configuration is read fresh on every call so runtime ``.env`` updates
(Streamlit settings persistence) are honoured without a process restart.
"""

from __future__ import annotations

import hashlib
import importlib
import os

import requests


def _ollama_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def hash_embedding(text: str, dim: int) -> list[float]:
    """Deterministic fallback embedding derived from the text's SHA-256.

    Not semantically meaningful; exists so the pipeline can run and be
    tested end-to-end without credentials or network access.
    """
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    out: list[float] = []
    counter = 0
    while len(out) < dim:
        block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for i in range(0, len(block), 4):
            if len(out) >= dim:
                break
            value = int.from_bytes(block[i : i + 4], "big")
            out.append((value / 4294967295.0) * 2.0 - 1.0)
        counter += 1
    return out


def _embed_openai(texts: list[str], model: str, api_key: str) -> list[list[float]]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def _embed_gemini(
    texts: list[str], model: str, api_key: str, dim: int
) -> list[list[float]]:
    try:
        genai = importlib.import_module("google.generativeai")
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Gemini embeddings require google-generativeai. "
            "Install it with: pip install google-generativeai"
        ) from exc
    genai.configure(api_key=api_key)
    vectors: list[list[float]] = []
    for text in texts:
        result = genai.embed_content(
            model=model,
            content=text,
            task_type="retrieval_document",
        )
        vectors.append(result["embedding"])
    return vectors


def _embed_ollama(
    texts: list[str],
    model: str,
    base_url: str,
    api_key: str | None,
    dim: int,
) -> list[list[float]]:
    """Ollama embeddings with per-text graceful degradation to hash."""
    vectors: list[list[float]] = []
    for text in texts:
        try:
            response = requests.post(
                f"{base_url}/api/embeddings",
                headers=_ollama_headers(api_key),
                json={"model": model, "prompt": text},
                timeout=60,
            )
            response.raise_for_status()
            vectors.append(response.json()["embedding"])
        except Exception:
            vectors.append(hash_embedding(text, dim))
    return vectors


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed ``texts`` using the configured provider (root-app contract)."""
    from rag_engine.config import get_settings

    if not texts:
        return []

    settings = get_settings()
    provider = settings.embed_provider
    dim = settings.effective_embed_dim

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for EMBED_PROVIDER=openai"
            )
        return _embed_openai(texts, settings.embed_model, settings.openai_api_key)

    if provider == "gemini":
        api_key = settings.gemini_api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required for "
                "EMBED_PROVIDER=gemini"
            )
        return _embed_gemini(texts, settings.gemini_embed_model, api_key, dim)

    if provider == "ollama":
        return _embed_ollama(
            texts,
            settings.ollama_embed_model,
            settings.ollama_base_url,
            settings.ollama_api_key,
            dim,
        )

    if provider == "local":
        return [hash_embedding(text, dim) for text in texts]

    raise ValueError(f"Unsupported EMBED_PROVIDER: {provider}")


def embed_query(question: str) -> list[float]:
    """Embed a single query string (symmetric with ``embed_texts``)."""
    return embed_texts([question])[0]
