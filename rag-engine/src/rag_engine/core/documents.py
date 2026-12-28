"""Document lifecycle: duplicate-safe ingest, replacement, deletion, listing.

Semantics (all verified by tests):

- **Duplicate-safe.** Ingesting byte-identical content under the same
  source id is detected by SHA-256 and skipped (``duplicate=True``) —
  no re-parsing, no re-embedding, no duplicate vectors.
- **Replacement.** Ingesting different content under an existing source
  id upserts the new chunks (stable ``uuid5`` point ids overwrite in
  place) and then deletes stale chunks at indexes >= the new chunk count,
  so a document that shrank cannot leak old fragments (G-013).
- **Deletion.** ``delete`` removes every point for the source (and owner
  scope) and is idempotent — deleting a missing document returns 0.
- **Crash window.** Upsert-then-cleanup (rather than delete-then-upsert)
  keeps the document continuously retrievable; a crash between the two
  steps is healed by re-running ingest (idempotent) — the same property
  the durable-execution workstream relies on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_engine.core.document_loader import (
    Chunk,
    DocumentLoadError,
    compute_hash,
    load_document_chunks,
)
from rag_engine.core.rag_chain import render_payloads
from rag_engine.core.retrieval import invalidate_query_cache
from rag_engine.core.vector_store import (
    QdrantStorage,
    get_qdrant_storage,
    point_id,
)


@dataclass
class IngestOutcome:
    source_id: str
    ingested: int
    duplicate: bool = False
    replaced: bool = False
    stale_deleted: int = 0
    content_hash: str | None = None
    pages: int | None = None


@dataclass
class DocumentSummary:
    source_id: str
    chunks: int
    content_hash: str | None
    pages: int | None = None


class DocumentService:
    """Lifecycle operations over one storage collection."""

    def __init__(self, storage: QdrantStorage | None = None):
        self.storage = storage or get_qdrant_storage()

    # ------------------------------------------------------------------
    # Reads (derived from the index — the index is the source of truth)
    # ------------------------------------------------------------------

    def find_by_source(
        self, source_id: str, owner: str | None = None
    ) -> DocumentSummary | None:
        for entry in self.storage.scroll_sources(owner=owner):
            if entry["source"] == source_id:
                return DocumentSummary(
                    source_id=source_id,
                    chunks=entry["chunks"],
                    content_hash=entry.get("content_hash"),
                )
        return None

    def list_documents(self, owner: str | None = None) -> list[DocumentSummary]:
        return [
            DocumentSummary(
                source_id=e["source"],
                chunks=e["chunks"],
                content_hash=e.get("content_hash"),
            )
            for e in self.storage.scroll_sources(owner=owner)
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ingest_document(
        self,
        path: str | Path,
        source_id: str | None = None,
        owner: str | None = None,
    ) -> IngestOutcome:
        p = Path(path)
        source_id = source_id or p.name
        content_hash = compute_hash(p.read_bytes())

        existing = self.find_by_source(source_id, owner=owner)
        if existing is not None and existing.content_hash == content_hash:
            return IngestOutcome(
                source_id=source_id,
                ingested=existing.chunks,
                duplicate=True,
                content_hash=content_hash,
            )

        chunks = load_document_chunks(p)
        outcome = self.ingest_chunks(
            chunks, source_id, content_hash, owner=owner
        )
        outcome.replaced = existing is not None
        return outcome

    def ingest_chunks(
        self,
        chunks: list[Chunk],
        source_id: str,
        content_hash: str | None = None,
        owner: str | None = None,
    ) -> IngestOutcome:
        from rag_engine.core.embeddings import embed_texts

        if not chunks:
            raise DocumentLoadError("No chunks to ingest")
        vectors = embed_texts([c.text for c in chunks])
        ids = [point_id(source_id, c.index) for c in chunks]
        payloads = render_payloads(chunks, source_id, content_hash)
        self.storage.upsert(ids, vectors, payloads, owner=owner)
        invalidate_query_cache()  # stale evidence must never be served

        # Stale cleanup: chunks beyond the new count must not survive
        # (documents that shrank on replacement).
        stale = self.storage.delete_stale_chunks(source_id, len(chunks))

        pages = None
        if chunks and all(c.page is not None for c in chunks):
            pages = max(c.page for c in chunks)  # type: ignore[arg-type]

        return IngestOutcome(
            source_id=source_id,
            ingested=len(chunks),
            content_hash=content_hash,
            stale_deleted=stale,
            pages=pages,
        )

    def delete_document(self, source_id: str, owner: str | None = None) -> int:
        invalidate_query_cache()  # stale evidence must never be served
        return self.storage.delete_by_source(source_id, owner=owner)
