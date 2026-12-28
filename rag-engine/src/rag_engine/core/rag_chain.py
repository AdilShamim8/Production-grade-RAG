"""RAG pipeline orchestrator (the real chain).

Replaces the previous file, which was an accidental byte-for-byte copy of
``vector_store.py`` (gap G-001): there was no chain, and both API routes
imported classes that did not exist. This module is the single place that
composes loading → embedding → indexing, and retrieval → generation.
"""

from __future__ import annotations

import time
from typing import Any

from rag_engine.core.document_loader import (
    Chunk,
    DocumentLoadError,
    compute_hash,
    load_document_chunks,
)
from rag_engine.core.embeddings import embed_texts
from rag_engine.core.generation import (
    context_prompt,
    generate_answer_with_mode,
)
from rag_engine.core.retrieval import search_contexts
from rag_engine.core.vector_store import QdrantStorage, get_qdrant_storage, point_id
from rag_engine.models.schemas import (
    QueryRequest,
    QueryResponse,
    RAGUpsertResult,
    SourceDocument,
)


def render_payloads(
    chunks: list[Chunk], source_id: str, content_hash: str | None = None
) -> list[dict[str, Any]]:
    """Point payloads with full provenance (source, page, chunk index)."""
    payloads: list[dict[str, Any]] = []
    for chunk in chunks:
        payload: dict[str, Any] = {
            "source": source_id,
            "text": chunk.text,
            "page": chunk.page,
            "chunk_index": chunk.index,
        }
        if content_hash:
            payload["content_hash"] = content_hash
        payloads.append(payload)
    return payloads


class RAGChain:
    """Composable pipeline used by both the packaged API and the root app."""

    def __init__(self, storage: QdrantStorage | None = None):
        self.storage = storage or get_qdrant_storage()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_chunks(
        self,
        chunks: list[Chunk],
        source_id: str,
        content_hash: str | None = None,
    ) -> RAGUpsertResult:
        if not chunks:
            raise DocumentLoadError("No chunks to ingest")
        vectors = embed_texts([c.text for c in chunks])
        if len(vectors) != len(chunks):  # defensive
            raise RuntimeError("embedding count mismatch")
        ids = [point_id(source_id, c.index) for c in chunks]
        payloads = render_payloads(chunks, source_id, content_hash)
        self.storage.upsert(ids, vectors, payloads)
        return RAGUpsertResult(ingested=len(chunks), source_id=source_id)

    def ingest_document(
        self, path: str, source_id: str | None = None
    ) -> RAGUpsertResult:
        from pathlib import Path

        p = Path(path)
        source_id = source_id or p.name
        content_hash = compute_hash(p.read_bytes())
        chunks = load_document_chunks(p)
        return self.ingest_chunks(chunks, source_id, content_hash)

    # Kept for API-route compatibility with the original signature.
    def ingest_pdf(self, pdf_path: str, source_id: str | None = None) -> RAGUpsertResult:
        return self.ingest_document(pdf_path, source_id)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, request: QueryRequest) -> QueryResponse:
        from rag_engine.config import get_settings
        from rag_engine.core.citations import (
            append_extractive_citations,
            build_citations,
            citation_prompt,
        )
        from rag_engine.core.generation import MODE_EXTRACTIVE
        from rag_engine.core.retrieval import (
            apply_context_budget,
            hybrid_search_contexts,
        )

        started = time.perf_counter()
        settings = get_settings()
        if settings.retrieval_strategy == "hybrid":
            found = hybrid_search_contexts(
                request.question,
                int(request.top_k),
                source_hint=request.source_hint,
                storage=self.storage,
            )
        else:
            found = search_contexts(
                request.question,
                int(request.top_k),
                source_hint=request.source_hint,
                storage=self.storage,
            )
        method = str(found.get("method", "dense"))

        contexts = found.get("contexts", [])
        records = found.get("records", [])
        contexts, records, context_chars = apply_context_budget(contexts, records)

        record_by_text = {str(r.get("text", "")): r for r in records}
        sources = [
            SourceDocument(
                content=text,
                source=str((record_by_text.get(text) or {}).get("source", "")),
                page=(record_by_text.get(text) or {}).get("page"),
                score=float((record_by_text.get(text) or {}).get("score") or 0.0),
                chunk_index=(record_by_text.get(text) or {}).get("chunk_index"),
            )
            for text in contexts
        ]

        answer_result = generate_answer_with_mode(
            citation_prompt(request.question, contexts)
        )
        if answer_result.mode == MODE_EXTRACTIVE:
            answer, citations = append_extractive_citations(
                answer_result.answer, contexts, records
            )
        else:
            answer = answer_result.answer
            citations = build_citations(answer, contexts, records)

        elapsed_ms = (time.perf_counter() - started) * 1000
        return QueryResponse(
            answer=answer,
            sources=sources,
            citations=citations,
            num_contexts=len(contexts),
            mode=answer_result.mode,
            degraded_reason=answer_result.degraded_reason,
            retrieval_method=method,
            context_chars=context_chars,
            query_time_ms=round(elapsed_ms, 2),
        )


# Singleton for route handlers that want the default chain.
rag_chain = None


def get_rag_chain() -> RAGChain:
    global rag_chain
    if rag_chain is None:
        rag_chain = RAGChain()
    return rag_chain
