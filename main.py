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

import hashlib
import logging
import os
from pathlib import Path

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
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
from rag_engine.observability.metrics import metrics
from rag_engine.security.uploads import UploadValidationError, resolve_confined_path

import engine_bootstrap  # noqa: F401  (sys.path side effect)

load_dotenv()

logger = logging.getLogger("uvicorn")

import time as _time_mod  # noqa: E402

_PROCESS_START = _time_mod.time()


def _extra_ingest_dirs() -> list[str]:
    raw = os.getenv("RAG_ALLOWED_INGEST_DIRS", "")
    return [d.strip() for d in raw.split(",") if d.strip()]


def resolve_ingest_path(requested: str) -> Path:
    """Confine ingest paths to the uploads dir + allowlisted roots."""
    return resolve_confined_path(requested, extra_dirs=_extra_ingest_dirs())


def get_request_owner(request: Request) -> str:
    """Owner identity for document scoping.

    Default posture is single-user (owner "local"). A deployment behind
    an authenticating proxy can set RAG_TRUSTED_OWNER_HEADER to read the
    trusted identity header; client-supplied values are otherwise
    ignored — identities never come from arbitrary client claims.
    """
    header = os.getenv("RAG_TRUSTED_OWNER_HEADER", "").strip()
    if header:
        value = request.headers.get(header, "").strip()
        if value:
            return value
    return "local"


def _install_security_middleware(app: FastAPI) -> None:
    from rag_engine.observability.logging import (
        configure_logging,
        set_request_id,
    )
    from rag_engine.security.rate_limit import limiter_from_env

    configure_logging(level=os.getenv("LOG_LEVEL", "INFO"))
    limiter = limiter_from_env()

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        import uuid as _uuid

        request_id = request.headers.get("X-Request-ID") or str(
            _uuid.uuid4()
        )
        set_request_id(request_id)
        try:
            response = await call_next(request)
        finally:
            set_request_id(None)
        response.headers["X-Request-ID"] = request_id
        return response

    if limiter is None:
        return

    @app.middleware("http")
    async def body_size_middleware(request: Request, call_next):
        """Reject oversized request bodies before buffering them (S-04)."""
        from rag_engine.config import get_settings

        max_bytes = int(
            get_settings().max_upload_size_mb * 1024 * 1024 * 2
        )  # 2x upload cap: JSON overhead allowance
        content_length = request.headers.get("Content-Length")
        if content_length and content_length.isdigit():
            if int(content_length) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "request body too large"},
                )
        return await call_next(request)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        retry_after = limiter.check(f"ip:{client_ip}")
        if retry_after is not None:
            return JSONResponse(
                status_code=429,
                content={"detail": "rate limit exceeded"},
                headers={"Retry-After": str(int(retry_after) + 1)},
            )
        return await call_next(request)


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
    """Durable ingestion with application-level idempotency and status.

    Steps (stable ids, each independently retryable):
      resolve-and-validate — confined path, content hash, job start,
                             duplicate/tombstone checks (permanent errors
                             raise NonRetriableError)
      load-and-chunk       — parsing (permanent on failure)
      embed-and-upsert     — embedding + upsert (transient on failure)
      finalize             — stale cleanup + job completion
    """

    from rag_engine.core.document_loader import Chunk
    from rag_engine.core.workflow_state import (
        IngestionStatusStore,
        JobStatus,
        classify_error,
        deterministic_event_id,
    )

    store = IngestionStatusStore()

    def _validate() -> dict:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id") or Path(pdf_path).name
        event_id = getattr(ctx.event, "id", None) or ""
        try:
            resolved = resolve_ingest_path(pdf_path)
            content_hash = hashlib.sha256(resolved.read_bytes()).hexdigest()
        except UploadValidationError as exc:
            record = store.start(event_id or pdf_path, source_id)
            store.fail(record.job_id, str(exc), permanent=True)
            raise inngest.NonRetriableError(f"rejected upload: {exc}") from exc
        except FileNotFoundError as exc:
            record = store.start(event_id or pdf_path, source_id)
            store.fail(record.job_id, str(exc), permanent=True)
            raise inngest.NonRetriableError(f"missing file: {exc}") from exc

        if store.is_tombstoned(source_id, content_hash):
            store.fail(event_id or pdf_path, "document deleted during ingestion", permanent=True)
            raise inngest.NonRetriableError(
                f"document {source_id} was deleted while ingestion was active"
            )

        job_id = event_id or deterministic_event_id(source_id, content_hash)
        record = store.start(
            job_id, source_id, content_hash, source_path=str(resolved)
        )

        # Duplicate means: same content AND the index still agrees with
        # the last successful job's chunk count. A lost write (index
        # shrank since the job succeeded) is NOT a duplicate — the
        # re-run must heal it.
        owner = ctx.event.data.get("owner", "local")
        duplicate = False
        existing = get_document_service().find_by_source(source_id, owner=owner)
        if (
            existing is not None
            and existing.content_hash == content_hash
            and record.status == JobStatus.INDEXED
            and existing.chunks == record.ingested
        ):
            duplicate = True
        return {
            "job_id": job_id,
            "source_id": source_id,
            "resolved_path": str(resolved),
            "content_hash": content_hash,
            "duplicate": duplicate,
        }

    def _load_chunks(validation: dict) -> RAGChunkAndSrc:
        from rag_engine.core.document_loader import load_and_chunk_pdf

        if validation["duplicate"]:
            return RAGChunkAndSrc(chunks=[], source_id=validation["source_id"])
        try:
            chunks = load_and_chunk_pdf(validation["resolved_path"])
        except Exception as exc:
            store.fail(validation["job_id"], f"parse failed: {exc}", permanent=True)
            raise inngest.NonRetriableError(f"parse failed: {exc}") from exc
        return RAGChunkAndSrc(chunks=chunks, source_id=validation["source_id"])

    def _upsert(validation: dict, chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        if validation["source_id"] and store.is_tombstoned(
            validation["source_id"], validation.get("content_hash")
        ):
            store.fail(
                validation["job_id"],
                "document deleted during ingestion",
                permanent=True,
            )
            raise inngest.NonRetriableError(
                f"document {validation['source_id']} deleted before write"
            )
        service = get_document_service()
        chunks = [
            Chunk(text=text, page=None, index=i)
            for i, text in enumerate(chunks_and_src.chunks)
        ]
        try:
            outcome = service.ingest_chunks(
                chunks,
                chunks_and_src.source_id or "",
                content_hash=validation.get("content_hash"),
                owner=ctx.event.data.get("owner", "local"),
            )
        except Exception as exc:
            # Transient by default: the job stays in processing so the
            # platform retry re-runs idempotent effects and heals.
            # Permanent errors fail the job and stop platform retries.
            classification = classify_error(exc)
            if classification == "permanent":
                store.fail(
                    validation["job_id"], f"upsert failed: {exc}", permanent=True
                )
                raise inngest.NonRetriableError(str(exc)) from exc
            store.note_error(validation["job_id"], f"upsert failed (transient): {exc}")
            raise
        return RAGUpsertResult(
            ingested=outcome.ingested,
            source_id=outcome.source_id,
            duplicate=False,
        )

    def _finalize(validation: dict, ingested: RAGUpsertResult) -> dict:
        store.succeed(validation["job_id"], ingested.ingested)
        return {
            "ingested": ingested.ingested,
            "source_id": ingested.source_id,
            "duplicate": validation["duplicate"],
            "content_hash": validation["content_hash"],
        }

    validation = await ctx.step.run("resolve-and-validate", _validate)
    if validation["duplicate"]:
        return {
            "ingested": 0,
            "source_id": validation["source_id"],
            "duplicate": True,
            "content_hash": validation["content_hash"],
        }
    chunks_and_src = await ctx.step.run(
        "load-and-chunk", lambda: _load_chunks(validation), output_type=RAGChunkAndSrc
    )
    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert(validation, chunks_and_src),
        output_type=RAGUpsertResult,
    )
    result = await ctx.step.run(
        "finalize", lambda: _finalize(validation, ingested)
    )
    return result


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
_install_security_middleware(app)


@app.post("/api/local-ingest")
async def local_ingest(payload: LocalIngestRequest, request: Request):
    """Duplicate-safe, confined ingestion of a document."""
    try:
        resolved = resolve_ingest_path(payload.pdf_path)
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_id = payload.source_id or resolved.name
    owner = get_request_owner(request)
    service = get_document_service()
    try:
        outcome = service.ingest_document(str(resolved), source_id, owner=owner)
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
async def list_documents(request: Request):
    """Index-derived listing of ingested documents (owner-scoped)."""
    service = get_document_service()
    owner = get_request_owner(request)
    return {
        "owner": owner,
        "documents": [
            {
                "source_id": d.source_id,
                "chunks": d.chunks,
                "content_hash": d.content_hash,
            }
            for d in service.list_documents(owner=owner)
        ]
    }


@app.get("/api/documents/{source_id}")
async def get_document(source_id: str, request: Request):
    service = get_document_service()
    found = service.find_by_source(
        source_id, owner=get_request_owner(request)
    )
    if found is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {source_id}")
    return {
        "source_id": found.source_id,
        "chunks": found.chunks,
        "content_hash": found.content_hash,
    }


@app.delete("/api/documents/{source_id}")
async def delete_document(source_id: str, request: Request):
    """Deletion is idempotent; deleted documents stop being retrievable.

    Also tombstones the source in the ingestion job registry so an
    in-flight durable ingestion aborts instead of resurrecting the
    document after deletion.
    """
    from rag_engine.core.workflow_state import IngestionStatusStore

    service = get_document_service()
    owner = get_request_owner(request)
    existing = service.find_by_source(source_id, owner=owner)
    deleted = service.delete_document(source_id, owner=owner)
    IngestionStatusStore().tombstone(
        source_id, existing.content_hash if existing else None
    )
    return {"deleted": deleted, "source_id": source_id}


@app.get("/api/ingestions")
async def list_ingestions(stale_only: bool = False):
    """Durable ingestion job status (survives restarts)."""
    from rag_engine.core.workflow_state import IngestionStatusStore

    store = IngestionStatusStore()
    records = (
        store.stale_processing() if stale_only else store.list_jobs()
    )
    return {
        "ingestions": [
            {
                "job_id": r.job_id,
                "source_id": r.source_id,
                "status": r.status,
                "attempts": r.attempts,
                "ingested": r.ingested,
                "error": r.error,
                "permanent": r.permanent,
                "updated_at": r.updated_at,
            }
            for r in records
        ]
    }


@app.post("/api/ingestions/{job_id}/rerun")
async def rerun_ingestion(job_id: str):
    """Recover a stale or failed job: re-run ingestion idempotently.

    Ingestion is at-least-once with idempotent effects, so a rerun
    heals partial indexes instead of duplicating data.
    """
    from rag_engine.core.workflow_state import IngestionStatusStore
    from rag_engine.security.uploads import UploadValidationError

    store = IngestionStatusStore()
    record = store.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
    if not record.source_path:
        raise HTTPException(
            status_code=409,
            detail="Job has no recorded source path; re-upload the document.",
        )
    try:
        resolved = resolve_ingest_path(record.source_path)
    except UploadValidationError as exc:
        raise HTTPException(
            status_code=410,
            detail=f"Original file is no longer ingestible: {exc}",
        ) from exc
    outcome = get_document_service().ingest_document(str(resolved))
    store.succeed(job_id, outcome.ingested)
    return {
        "job_id": job_id,
        "ingested": outcome.ingested,
        "duplicate": outcome.duplicate,
        "replaced": outcome.replaced,
    }


@app.get("/api/ingestions/{job_id}")
async def get_ingestion(job_id: str):
    from rag_engine.core.workflow_state import IngestionStatusStore

    record = IngestionStatusStore().get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
    return {
        "job_id": record.job_id,
        "source_id": record.source_id,
        "status": record.status,
        "attempts": record.attempts,
        "ingested": record.ingested,
        "error": record.error,
        "permanent": record.permanent,
        "updated_at": record.updated_at,
    }



@app.post("/api/local-query-context")
async def local_query_context(payload: LocalQueryRequest, request: Request):
    found = search_contexts(
        payload.question,
        int(payload.top_k),
        payload.source_hint,
        owner=get_request_owner(request),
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
async def local_query_ai(payload: LocalQueryRequest, request: Request):
    from rag_engine.core.citations import (
        append_extractive_citations,
        build_citations,
        citation_prompt,
    )
    from rag_engine.core.generation import MODE_EXTRACTIVE
    from rag_engine.core.retrieval import apply_context_budget

    settings = get_settings()
    owner = get_request_owner(request)
    with metrics.timed("retrieval"):
        if settings.retrieval_strategy == "hybrid":
            from rag_engine.core.retrieval import hybrid_search_contexts

            found = hybrid_search_contexts(
                payload.question, int(payload.top_k), payload.source_hint,
                owner=owner,
            )
        else:
            found = search_contexts(
                payload.question, int(payload.top_k), payload.source_hint,
                owner=owner,
            )
    contexts = found.get("contexts", [])
    records = found.get("records", [])
    contexts, records, context_chars = apply_context_budget(contexts, records)

    with metrics.timed("generation"):
        answer_result = generate_answer_with_mode(
            citation_prompt(payload.question, contexts)
        )
    metrics.increment("queries_total")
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
        "latency_ms": {
            "retrieval": metrics.histogram("retrieval").count
            and round(metrics.histogram("retrieval").total_ms, 1),
            "generation": round(metrics.histogram("generation").total_ms, 1),
        },
    }



@app.get("/api/health")
async def health():
    """Honest health: storage mode, counts, uptime, metrics snapshot."""
    import time as _time

    from rag_engine.config import get_settings

    settings = get_settings()
    storage_info = {"connected": False, "mode": "unavailable", "documents": 0}
    try:
        from vector_db import get_qdrant_storage

        storage = get_qdrant_storage()
        storage_info = {
            "connected": True,
            "mode": storage.mode,
            "documents": storage.count(),
        }
    except Exception as exc:  # noqa: BLE001 - health must never raise
        storage_info["error"] = str(exc)[:200]
    return {
        "status": "healthy" if storage_info.get("connected") else "degraded",
        "storage": storage_info,
        "collection": settings.qdrant_collection,
        "embed_provider": settings.embed_provider,
        "embed_dim": settings.effective_embed_dim,
        "llm_provider": settings.llm_provider,
        "uptime_seconds": round(_time.time() - _PROCESS_START, 1),
        "version": "0.2.0",
    }


@app.get("/api/metrics")
async def metrics_snapshot():
    """Process-lifetime latency/call metrics (in-process only)."""
    return metrics.snapshot()


@app.get("/api/readiness")
async def readiness():
    """Readiness: can the app serve queries right now."""
    try:
        from vector_db import get_qdrant_storage

        storage = get_qdrant_storage()
        storage.count()
        return {"ready": True, "storage_mode": storage.mode}
    except Exception as exc:  # noqa: BLE001
        return {"ready": False, "reason": str(exc)[:200]}



inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
