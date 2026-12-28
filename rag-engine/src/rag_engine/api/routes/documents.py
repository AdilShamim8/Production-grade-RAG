"""Document lifecycle routes (packaged API).

Parity with the root application: duplicate-safe ingestion (content
hash), replacement with stale-chunk cleanup, idempotent deletion, and
index-derived listing — the same DocumentService semantics the root API
uses, so both surfaces cannot drift.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from rag_engine.core.document_loader import DocumentLoadError
from rag_engine.core.documents import DocumentService
from rag_engine.models.schemas import DocumentDeleteResult, IngestDocumentRequest, RAGUpsertResult
from rag_engine.security.uploads import UploadValidationError, resolve_confined_path

router = APIRouter(prefix="/documents", tags=["documents"])


def _service() -> DocumentService:
    return DocumentService()


@router.post("/ingest", response_model=RAGUpsertResult)
def ingest_document(payload: IngestDocumentRequest) -> RAGUpsertResult:
    service = _service()
    try:
        resolved = resolve_confined_path(payload.pdf_path)
        outcome = service.ingest_document(
            str(resolved), source_id=payload.source_id or resolved.name
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DocumentLoadError, UploadValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RAGUpsertResult(
        ingested=outcome.ingested,
        source_id=outcome.source_id,
        duplicate=outcome.duplicate,
    )


@router.get("")
def list_documents():
    return {
        "documents": [
            {
                "source_id": d.source_id,
                "chunks": d.chunks,
                "content_hash": d.content_hash,
            }
            for d in _service().list_documents()
        ]
    }


@router.get("/{source_id}")
def get_document(source_id: str):
    found = _service().find_by_source(source_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {source_id}")
    return {
        "source_id": found.source_id,
        "chunks": found.chunks,
        "content_hash": found.content_hash,
    }


@router.delete("/{source_id}", response_model=DocumentDeleteResult)
def delete_document(source_id: str) -> DocumentDeleteResult:
    deleted = _service().delete_document(source_id)
    return DocumentDeleteResult(deleted=deleted, source_id=source_id)
