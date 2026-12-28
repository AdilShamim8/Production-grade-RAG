"""Programmatic usage of the engine (no HTTP, no UI).

Run from the repository root:

    python examples/basic_usage.py

Zero credentials: local hash embeddings + extractive answering, embedded
Qdrant under a temp directory. For real retrieval quality set a proper
embedding provider in the environment first.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_bootstrap  # noqa: E402,F401

os.environ.setdefault("EMBED_PROVIDER", "local")
os.environ.setdefault("LLM_PROVIDER", "local")
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:1")

tmp = Path(tempfile.mkdtemp(prefix="example_"))
os.environ["QDRANT_PATH"] = str(tmp / "qdrant")
os.environ["QDRANT_COLLECTION"] = "example_docs"
os.environ["UPLOADS_DIR"] = str(tmp / "uploads")

from rag_engine.core.documents import DocumentService  # noqa: E402
from rag_engine.core.rag_chain import RAGChain  # noqa: E402
from rag_engine.models.schemas import QueryRequest  # noqa: E402

uploads = Path(os.environ["UPLOADS_DIR"])
uploads.mkdir(parents=True, exist_ok=True)
doc = uploads / "handbook.txt"
doc.write_text(
    "The quarterly budget is 42 million dollars. "
    "The support email is support@example.com. " * 8,
    encoding="utf-8",
)

service = DocumentService()
outcome = service.ingest_document(str(doc))
print(f"ingested: {outcome.ingested} chunks (duplicate={outcome.duplicate})")

chain = RAGChain()
response = chain.query(
    QueryRequest(question="What is the quarterly budget?", top_k=3)
)
print(f"mode:      {response.mode}  (honest label)")
print(f"answer:    {response.answer[:140]}")
print(f"citations: {[(c.marker, c.source, c.valid) for c in response.citations]}")
print(f"latency:   {response.query_time_ms} ms via {response.retrieval_method}")

deleted = service.delete_document(doc.name)
print(f"deleted:   {deleted} points; listing now {len(service.list_documents())}")
