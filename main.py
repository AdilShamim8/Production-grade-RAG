"""Root application: FastAPI + Inngest functions for the RAG pipeline.

Consolidated architecture (gap G-028): business logic — retrieval ranking,
provider generation, embeddings, storage, document lifecycle — now lives
once in the ``rag_engine`` package; this module composes it into the
root app's endpoints and durable workflows. Existing endpoints keep their
contracts; new capabilities: document listing, deletion, duplicate-safe
ingestion, confined ingest paths, and honest answer-mode labels.

Security posture: single-user local application by default. Ingest paths
must resolve inside the uploads directory (or explicitly allowlisted
roots via RAG_ALLOWED_INGEST_DIRS) — G-029.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_engine.config import get_settings
from rag_engine.core.documents import DocumentService
from rag_engine.core.generation import (
    MODE_EXTRACTIVE,
    generate_answer_with_mode,
)
from rag_engine.core.retrieval import search_contexts
from rag_engine.models.schemas import (
    RAGChunkAndSrc,
    RAGSearchResult,
    RAGUpsertResult,
)
from rag_engine.security.uploads import UploadValidationError, resolve_confined_path

import engine_bootstrap  # noqa: F401  (sys.path side effect)

load_dotenv()

logger = logging.getLogger("uvicorn")


def _extra_ingest_dirs() -> list[str]:
    raw = os.getenv("RAG_ALLOWED_INGEST_DIRS", "")
    return [d.strip() for d in raw.split(",") if d.strip()]


def resolve_ingest_path(requested: str) -> Path:
    """Confine ingest paths to the uploads dir + allowlisted roots."""
    return resolve_confined_path(requested, extra_dirs=_extra_ingest_dirs())


def get_document_service() -> DocumentService:
    from vector_db import get_qdrant_storage

    return DocumentService(storage=get_qdrant_storage())


# ---------------------------------------------------------------------------
# Inngest durable workflows
# ---------------------------------------------------------------------------

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


async def rag_ingest_pdf_impl(ctx: inngest.Context):
    """Durable ingestion: load → chunk → embed+upsert → cleanup stale."""

    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", Path(pdf_path).name)
        resolved = resolve_ingest_path(pdf_path)
        chunks = _load_chunks_for_ingest(resolved)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        from rag_engine.core.document_loader import Chunk

        service = get_document_service()
        chunks = [
            Chunk(text=text, page=None, index=i)
            for i, text in enumerate(chunks_and_src.chunks)
        ]
        return _upsert_chunks(service, chunks_and_src.source_id, chunks)

    chunks_and_src = await ctx.step.run(
        "load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc
    )
    ingested = await ctx.step.run(
        "embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult
    )
    return ingested.model_dump()


rag_ingest_pdf = inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    throttle=inngest.Throttle(
        limit=2, period=__import__("datetime").timedelta(minutes=1)
    ),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=__import__("datetime").timedelta(hours=4),
        key="event.data.source_id",
    ),
)(rag_ingest_pdf_impl)


def _load_chunks_for_ingest(resolved_path: Path) -> list[str]:
    from rag_engine.core.document_loader import load_and_chunk_pdf

    return load_and_chunk_pdf(str(resolved_path))


def _upsert_chunks(service: DocumentService, source_id: str, chunks) -> RAGUpsertResult:
    outcome = service.ingest_chunks(chunks, source_id)
    return RAGUpsertResult(
        ingested=outcome.ingested,
        source_id=outcome.source_id,
        duplicate=outcome.duplicate,
    )


async def rag_query_pdf_ai_impl(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5, source_hint: str | None = None) -> RAGSearchResult:
        found = search_contexts(question, top_k, source_hint)
        return RAGSearchResult(
            contexts=found["contexts"], sources=found["sources"]
        )

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    source_hint = ctx.event.data.get("source_hint")

    found = await ctx.step.run(
        "embed-and-search",
        lambda: _search(question, top_k, source_hint),
        output_type=RAGSearchResult,
    )

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    def _safe_answer():
        result = generate_answer_with_mode(user_content)
        return result.answer

    answer = await ctx.step.run("llm-answer", _safe_answer)
    return {
        "answer": answer,
        "sources": found.sources,
        "num_contexts": len(found.contexts),
    }


rag_query_pdf_ai = inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)(rag_query_pdf_ai_impl)


# ---------------------------------------------------------------------------
# Local API endpoints
# ---------------------------------------------------------------------------


class LocalIngestRequest(BaseModel):
    pdf_path: str
    source_id: str | None = None


class LocalQueryRequest(BaseModel):
    question: str
    top_k: int = 5
    source_hint: str | None = None


class LocalDeleteRequest(BaseModel):
    source_id: str


app = FastAPI(title="Production-grade RAG", version="0.2.0")


@app.post("/api/local-ingest")
async def local_ingest(payload: LocalIngestRequest):
    """Duplicate-safe, confined ingestion of a document."""
    try:
        resolved = resolve_ingest_path(payload.pdf_path)
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_id = payload.source_id or resolved.name
    service = get_document_service()
    try:
        outcome = service.ingest_document(str(resolved), source_id)
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ingestion failed for %s", resolved)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    return {
        "ingested": outcome.ingested,
        "source_id": outcome.source_id,
        "duplicate": outcome.duplicate,
        "replaced": outcome.replaced,
        "stale_deleted": outcome.stale_deleted,
        "content_hash": outcome.content_hash,
    }


@app.get("/api/documents")
async def list_documents():
    """Index-derived listing of ingested documents."""
    service = get_document_service()
    return {
        "documents": [
            {
                "source_id": d.source_id,
                "chunks": d.chunks,
                "content_hash": d.content_hash,
            }
            for d in service.list_documents()
        ]
    }


@app.get("/api/documents/{source_id}")
async def get_document(source_id: str):
    service = get_document_service()
    found = service.find_by_source(source_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {source_id}")
    return {
        "source_id": found.source_id,
        "chunks": found.chunks,
        "content_hash": found.content_hash,
    }


@app.delete("/api/documents/{source_id}")
async def delete_document(source_id: str):
    """Deletion is idempotent; deleted documents stop being retrievable."""
    service = get_document_service()
    deleted = service.delete_document(source_id)
    return {"deleted": deleted, "source_id": source_id}



@app.post("/api/local-query-context")
async def local_query_context(payload: LocalQueryRequest):
    found = search_contexts(
        payload.question, int(payload.top_k), payload.source_hint
    )
    contexts = found.get("contexts", [])
    from rag_engine.core.generation import evidence_only_answer

    answer = evidence_only_answer(payload.question, contexts)
    return {
        "answer": answer,
        "sources": found.get("sources", []),
        "num_contexts": len(contexts),
        "mode": MODE_EXTRACTIVE,
    }


@app.post("/api/local-query-ai")
async def local_query_ai(payload: LocalQueryRequest):
    from rag_engine.core.citations import (
        append_extractive_citations,
        build_citations,
        citation_prompt,
    )
    from rag_engine.core.generation import MODE_EXTRACTIVE
    from rag_engine.core.retrieval import apply_context_budget

    settings = get_settings()
    if settings.retrieval_strategy == "hybrid":
        from rag_engine.core.retrieval import hybrid_search_contexts

        found = hybrid_search_contexts(
            payload.question, int(payload.top_k), payload.source_hint
        )
    else:
        found = search_contexts(
            payload.question, int(payload.top_k), payload.source_hint
        )
    contexts = found.get("contexts", [])
    records = found.get("records", [])
    contexts, records, context_chars = apply_context_budget(contexts, records)

    answer_result = generate_answer_with_mode(
        citation_prompt(payload.question, contexts)
    )
    if answer_result.mode == MODE_EXTRACTIVE:
        answer, citations = append_extractive_citations(
            answer_result.answer, contexts, records
        )
        citations_payload = [c.model_dump() for c in citations]
    else:
        answer = answer_result.answer
        citations_payload = [
            c.model_dump() for c in build_citations(answer, contexts, records)
        ]

    return {
        "answer": answer,
        "sources": found.get("sources", []),
        "num_contexts": len(contexts),
        "mode": answer_result.mode,
        "degraded_reason": answer_result.degraded_reason,
        "retrieval_method": found.get("method", "dense"),
        "context_chars": context_chars,
        "citations": citations_payload,
    }


inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
