"""Query routes (packaged API)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from rag_engine.core.rag_chain import get_rag_chain
from rag_engine.core.vector_store import DimensionMismatchError
from rag_engine.models.schemas import QueryRequest, QueryResponse
from rag_engine.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    try:
        return get_rag_chain().query(request)
    except DimensionMismatchError as exc:
        # Configuration/system error, not the client's fault.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc
