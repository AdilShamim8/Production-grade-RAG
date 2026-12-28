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
import time
from functools import lru_cache

import requests

# OpenAI embeddings accept at most 2048 inputs per request; larger
# corpora must be sliced into batches (a 3000-chunk document used to
# fail the whole ingestion).
OPENAI_EMBED_BATCH = 2048

# Transient provider failures worth retrying with backoff.
_RETRYABLE_NAME_MARKERS = ("connection", "timeout", "ratelimit", "temporarily", "unavailable")


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    return any(marker in name for marker in _RETRYABLE_NAME_MARKERS)


def retry_transient(fn, attempts: int = 3, base_delay_s: float = 0.4):
    """Retry a callable on transient failures with exponential backoff.

    Authentication/validation errors raise immediately (retrying cannot
    help); connection/timeout/rate-limit errors back off and retry.
    """
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if not _is_retryable(exc) or attempt == attempts - 1:
                raise
            last_exc = exc
            time.sleep(base_delay_s * (2**attempt))
    raise last_exc  # pragma: no cover - unreachable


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


def reset_provider_caches() -> None:
    """Clear cached provider clients (test/refresh hook)."""
    _openai_embed_client.cache_clear()


@lru_cache(maxsize=4)
def _openai_embed_client(api_key: str, timeout_s: float = 30.0):
    """Cached client: connection reuse instead of a new client per call."""
    from openai import OpenAI

    return OpenAI(api_key=api_key, timeout=timeout_s)


def _embed_openai(texts: list[str], model: str, api_key: str) -> list[list[float]]:
    from rag_engine.config import get_settings

    client = _openai_embed_client(api_key, get_settings().provider_timeout_s)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), OPENAI_EMBED_BATCH):
        batch = texts[start : start + OPENAI_EMBED_BATCH]
        response = retry_transient(
            lambda b=batch: client.embeddings.create(model=model, input=b)
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors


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
    _ = settings  # provider_timeout_s consumed per provider below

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
