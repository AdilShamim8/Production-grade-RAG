"""Compatibility wrapper: data contracts live in rag_engine.models.

Re-exports the shared schemas. The previous file declared
``source_id: str = None`` (implicit Optional — invalid typing tolerated
only by recent Pydantic builds) and a typo'd ``RAQQueryResult``; the
engine schemas fix both, and the typo name remains available as a
deprecated alias.
"""

from __future__ import annotations

from rag_engine.models.schemas import (  # noqa: F401
    RAGChunkAndSrc,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
    RAQQueryResult,  # deprecated typo alias
)

import engine_bootstrap  # noqa: F401  (sys.path side effect)
