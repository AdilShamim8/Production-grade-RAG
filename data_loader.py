"""Compatibility wrapper: document loading and embedding live in rag_engine.

The flat root application historically carried its own copies of the PDF
loading, chunking and multi-provider embedding logic (gap G-028 — provider
code duplicated across files and stacks). Those modules now live once in
``rag_engine.core`` and this file re-exports them so every existing import
path keeps working.
"""

from __future__ import annotations

from rag_engine.core.document_loader import (  # noqa: F401
    DocumentLoadError,
    load_and_chunk_pdf,
    load_document_chunks,
)
from rag_engine.core.embeddings import (  # noqa: F401
    embed_texts,
    hash_embedding,
)

import engine_bootstrap  # noqa: F401  (sys.path side effect)
