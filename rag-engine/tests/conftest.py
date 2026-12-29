import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """Every test gets a hermetic environment.

    - local providers (no credentials, deterministic hash embeddings)
    - unreachable QDRANT_URL so storage falls back to embedded mode under
      a per-test temp directory
    - no .env file interference (cwd-independent)
    """
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION", "test_docs")
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Reset module singletons so per-test storage paths take effect.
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
