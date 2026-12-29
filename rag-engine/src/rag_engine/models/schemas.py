"""Pydantic contracts shared by the engine, both APIs, and the UIs.

These models are the single source of truth for inter-component data
shapes. The root application's ``custom_types.py`` re-exports them for
backwards compatibility (the previous root module carried the
``RAQQueryResult`` typo and an implicit-Optional field; the typo is kept
as a deprecated alias so old imports keep working).
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


# ---------------------------------------------------------------------------
# Ingestion contracts (root + packaged API + Inngest steps)
# ---------------------------------------------------------------------------


class RAGChunkAndSrc(BaseModel):
    """Chunks plus the source identity carried between workflow steps."""

    chunks: list[str]
    source_id: str | None = None


class RAGUpsertResult(BaseModel):
    ingested: int
    source_id: str | None = None
    duplicate: bool = False


class IngestDocumentRequest(BaseModel):
    """Ingestion request accepted by the packaged API (path-based)."""

    pdf_path: str
    source_id: str | None = None


class DocumentDeleteResult(BaseModel):
    deleted: int
    source_id: str


class DocumentRecord(BaseModel):
    """Registry entry describing one indexed document."""

    source_id: str
    content_hash: str
    chunk_count: int
    status: DocumentStatus
    pages: int | None = None
    bytes: int | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


# ---------------------------------------------------------------------------
# Retrieval / query contracts
# ---------------------------------------------------------------------------


class RAGSearchResult(BaseModel):
    contexts: list[str]
    sources: list[str]
    records: list[dict] = Field(default_factory=list)


class RAGQueryResult(BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
    mode: str = Field(
        default="model",
        description="model | extractive | fallback — never pretend a "
        "degraded answer is a model-generated one",
    )
    degraded_reason: str | None = Field(
        default=None, description="set when mode != model"
    )


class RAQQueryResult(RAGQueryResult):
    """Deprecated typo'd alias retained for backwards compatibility."""

    def __init__(self, *args, **kwargs) -> None:  # noqa: D107
        warnings.warn(
            "RAQQueryResult is a legacy typo; use RAGQueryResult",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    source_hint: str | None = None


class Citation(BaseModel):
    """A validated reference from the answer into retrieved evidence."""

    marker: int = Field(..., ge=1)
    source: str
    page: int | None = None
    snippet: str = Field(default="", max_length=300)
    valid: bool = Field(
        default=True,
        description="False when the marker references evidence that was "
        "not retrieved (hallucinated citation)",
    )


class SourceDocument(BaseModel):
    content: str
    source: str
    page: int | None = None
    score: float = 0.0
    chunk_index: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    num_contexts: int = 0
    mode: str = "model"
    degraded_reason: str | None = None
    retrieval_method: str = "dense"
    context_chars: int = 0
    query_time_ms: float = 0.0
    tokens_used: int | None = None
    model: str | None = None


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    storage_mode: str = "unknown"
    documents_indexed: int = 0
    collection: str | None = None
    embed_dim: int | None = None
    uptime_seconds: float = 0.0
    version: str = "0.1.0"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


class IngestEvent(BaseModel):
    """Payload for the rag/ingest_pdf durable event."""

    pdf_path: str
    source_id: str | None = None
    content_hash: str | None = None

    @model_validator(mode="after")
    def _default_source(self) -> "IngestEvent":
        if not self.source_id:
            self.source_id = self.pdf_path
        return self
