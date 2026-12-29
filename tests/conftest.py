"""Root application test suite.

Everything runs offline: local hash embeddings, local extractive
generation, unreachable QDRANT_URL forcing embedded-Qdrant fallback, and
a temp uploads directory. The app under test is the real ``main.py``
FastAPI service via TestClient.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION", "root_test_docs")
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAG_STATUS_FILE", str(tmp_path / "status.json"))
    monkeypatch.delenv("RAG_ALLOWED_INGEST_DIRS", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import rag_engine.core.vector_store as vs

    vs._shared_store = None
    import rag_engine.core.rag_chain as rc

    rc.rag_chain = None
    from rag_engine.core.retrieval import invalidate_query_cache

    invalidate_query_cache()
    yield
    vs._shared_store = None
    rc.rag_chain = None
    invalidate_query_cache()


@pytest.fixture(scope="session")
def app_client():
    """Import main once per session after the environment is controlled."""
    from fastapi.testclient import TestClient

    import main

    return TestClient(main.app)


@pytest.fixture()
def client(app_client, monkeypatch, tmp_path):
    """Fresh embedded storage per test (same app instance)."""
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION", f"docs_{id(object())}")
    import rag_engine.core.vector_store as vs

    vs._shared_store = None
    yield app_client
    vs._shared_store = None


@pytest.fixture()
def sample_doc(tmp_path):
    """A document written inside the uploads directory."""
    uploads = tmp_path / "uploads"
    uploads.mkdir(exist_ok=True)
    doc = uploads / "handbook.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. "
        "The support email is support@example.com. " * 20,
        encoding="utf-8",
    )
    return doc
