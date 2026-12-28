"""Compatibility wrapper: vector storage lives in rag_engine.

Re-exports the storage layer so existing imports
(``get_qdrant_storage``, ``QdrantStorage``) keep working; the engine
version adds the dimension guard, delete and scroll operations.
"""

from __future__ import annotations

from rag_engine.core.vector_store import (  # noqa: F401
    DimensionMismatchError,
    QdrantStorage,
    get_qdrant_storage,
    point_id,
)

import engine_bootstrap  # noqa: F401  (sys.path side effect)
