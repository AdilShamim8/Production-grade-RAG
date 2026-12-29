"""Qdrant vector storage with lifecycle operations.

Extends the root application's storage wrapper (remote→embedded fallback,
singleton, atexit close) with the lifecycle the product needs:

- **dimension guard** — refuses to mix embedding spaces (gap G-016): if the
  collection exists with a different vector size, a clear error names both
  dimensions instead of an opaque failure at query time;
- **payload-filtered search** — source/owner filters are pushed into the
  Qdrant query instead of post-filtering in Python (gap G-031);
- **delete-by-source and scroll** — document replacement and deletion
  become possible (gap G-013);
- **stable point IDs** — ``uuid5(NAMESPACE_URL, "{source_id}:{index}")``
  keeps re-ingestion idempotent.
"""

from __future__ import annotations

import atexit
import os
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)


class DimensionMismatchError(RuntimeError):
    """Raised when the requested vector size conflicts with the collection."""


def point_id(source_id: str, chunk_index: int) -> str:
    """Deterministic point id — same content position maps to the same id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{chunk_index}"))


def source_filter(source: str) -> Filter:
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])


class QdrantStorage:
    """Thin, testable wrapper over a Qdrant client."""

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        dim: int | None = None,
        client: QdrantClient | None = None,
        local_path: str | None = None,
    ):
        from rag_engine.config import get_settings

        settings = get_settings()
        self.collection = collection or settings.qdrant_collection
        self.dim = dim or settings.effective_embed_dim
        local_path = local_path or settings.qdrant_path

        if client is not None:
            self.client = client
            self._mode = "injected"
        else:
            url = url or settings.qdrant_url
            try:
                candidate = QdrantClient(url=url, timeout=30)
                candidate.get_collections()
                self.client = candidate
                self._mode = "remote"
            except Exception:
                self.client = self._create_local_client(local_path)
                self._mode = "embedded"

        self._ensure_collection()

    @property
    def mode(self) -> str:
        return self._mode

    @staticmethod
    def _create_local_client(path: str) -> QdrantClient:
        try:
            return QdrantClient(path=path)
        except RuntimeError as exc:
            # Embedded Qdrant storage is single-process for a given path.
            if "already accessed by another instance" not in str(exc):
                raise
            fallback_path = f"{path}_pid_{os.getpid()}"
            os.makedirs(fallback_path, exist_ok=True)
            return QdrantClient(path=fallback_path)

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            size = None
            params = getattr(info.config, "params", None)
            if params is not None and getattr(params, "vectors", None):
                size = params.vectors.size
            if size is not None and int(size) != int(self.dim):
                raise DimensionMismatchError(
                    f"Collection '{self.collection}' stores {size}-dim vectors; "
                    f"this configuration uses {self.dim}-dim "
                    f"(EMBED_PROVIDER/EMBED_DIM changed?). Refusing to mix "
                    f"embedding spaces. Use a new QDRANT_COLLECTION or "
                    f"delete the existing one."
                )
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        try:
            for key in ("source", "owner", "content_hash"):
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=key,
                    field_schema="keyword",
                )
        except Exception:
            # Index creation is an optimization, not a correctness gate.
            pass

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        owner: str | None = None,
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("ids, vectors and payloads must be same length")
        points = []
        for i in range(len(ids)):
            payload = dict(payloads[i])
            if owner is not None and "owner" not in payload:
                payload["owner"] = owner
            points.append(
                PointStruct(id=ids[i], vector=vectors[i], payload=payload)
            )
        if points:
            self.client.upsert(collection_name=self.collection, points=points)

    def delete_by_source(self, source: str, owner: str | None = None) -> int:
        """Delete all points for a source (owner-scoped when given)."""
        conditions = [FieldCondition(key="source", match=MatchValue(value=source))]
        if owner is not None:
            conditions.append(
                FieldCondition(key="owner", match=MatchValue(value=owner))
            )
        flt = Filter(must=conditions)
        existing = self.client.count(
            collection_name=self.collection,
            count_filter=flt,
            exact=True,
        )
        self.client.delete(
            collection_name=self.collection,
            points_selector=flt,
        )
        return existing.count

    def delete_stale_chunks(self, source: str, from_index: int) -> int:
        """Remove points whose chunk_index >= from_index for ``source``.

        Re-ingesting a document that shrank (fewer chunks than before)
        must not leave the old, higher-index points retrievable forever
        (gap G-013). Qdrant upsert only replaces ids that are re-written;
        stale ids beyond the new chunk count survive unless deleted.
        """
        flt = Filter(
            must=[
                FieldCondition(key="source", match=MatchValue(value=source)),
                FieldCondition(key="chunk_index", range=Range(gte=from_index)),
            ]
        )
        existing = self.client.count(
            collection_name=self.collection,
            count_filter=flt,
            exact=True,
        )
        if existing.count:
            self.client.delete(
                collection_name=self.collection,
                points_selector=flt,
            )
        return existing.count

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def _query_points(self, query_vector, top_k: int, qfilter: Filter | None):
        kwargs: dict[str, Any] = dict(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        )
        if qfilter is not None:
            kwargs["query_filter"] = qfilter
        return self.client.query_points(**kwargs).points

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source: str | None = None,
        owner: str | None = None,
    ) -> dict:
        """Root-app contract: ``{"contexts", "sources", "records"}``.

        ``source``/``owner`` are pushed down as a Qdrant payload filter so
        scoping happens *before* the top-K cut, not after (G-031).
        """
        conditions = []
        if source is not None:
            conditions.append(
                FieldCondition(key="source", match=MatchValue(value=source))
            )
        if owner is not None:
            conditions.append(
                FieldCondition(key="owner", match=MatchValue(value=owner))
            )
        qfilter = Filter(must=conditions) if conditions else None

        contexts: list[str] = []
        sources: list[str] = []
        records: list[dict] = []
        seen_sources: set[str] = set()

        for r in self._query_points(query_vector, top_k, qfilter):
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            if not text:
                continue
            src = payload.get("source", "")
            contexts.append(text)
            if src and src not in seen_sources:
                seen_sources.add(src)
                sources.append(src)
            records.append(
                {
                    "id": str(r.id),
                    "text": text,
                    "source": src,
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index"),
                    "score": float(r.score) if r.score is not None else None,
                }
            )

        return {"contexts": contexts, "sources": sources, "records": records}

    def scroll_sources(self, owner: str | None = None) -> list[dict]:
        """List distinct indexed documents with chunk counts (for registry/UI)."""
        conditions = []
        if owner is not None:
            conditions.append(
                FieldCondition(key="owner", match=MatchValue(value=owner))
            )
        qfilter = Filter(must=conditions) if conditions else None
        aggregates: dict[str, dict] = {}
        offset = None
        while True:
            response = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=qfilter,
                limit=256,
                with_payload=True,
                offset=offset,
            )
            points, next_offset = response if isinstance(response, tuple) else (
                response,
                None,
            )
            for r in points:
                payload = r.payload or {}
                src = payload.get("source", "")
                if not src:
                    continue
                agg = aggregates.setdefault(
                    src,
                    {"source": src, "chunks": 0, "pages": set(), "hash": None},
                )
                agg["chunks"] += 1
                if payload.get("page") is not None:
                    agg["pages"].add(payload["page"])
                if payload.get("content_hash"):
                    agg["hash"] = payload["content_hash"]
            if not next_offset:
                break
            offset = next_offset
        out = []
        for src in sorted(aggregates):
            agg = aggregates[src]
            out.append(
                {
                    "source": src,
                    "chunks": agg["chunks"],
                    "pages": len(agg["pages"]),
                    "content_hash": agg["hash"],
                }
            )
        return out

    def count(self, source: str | None = None, owner: str | None = None) -> int:
        conditions = []
        if source is not None:
            conditions.append(
                FieldCondition(key="source", match=MatchValue(value=source))
            )
        if owner is not None:
            conditions.append(
                FieldCondition(key="owner", match=MatchValue(value=owner))
            )
        flt = Filter(must=conditions) if conditions else None
        return self.client.count(
            collection_name=self.collection,
            count_filter=flt,
            exact=True,
        ).count

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


_shared_store: QdrantStorage | None = None


def get_qdrant_storage() -> QdrantStorage:
    global _shared_store
    if _shared_store is None:
        _shared_store = QdrantStorage()
    return _shared_store


@atexit.register
def _close_shared_store() -> None:
    global _shared_store
    if _shared_store is not None:
        _shared_store.close()
        _shared_store = None
