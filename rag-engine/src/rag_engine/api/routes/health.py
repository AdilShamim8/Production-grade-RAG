"""Health and readiness endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter

from rag_engine.models.schemas import HealthResponse
from rag_engine.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)
START_TIME = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Liveness + dependency check. Reports storage mode honestly."""
    from rag_engine.config import get_settings

    settings = get_settings()
    health = {
        "connected": False,
        "storage_mode": "unavailable",
        "documents_indexed": 0,
    }
    try:
        from rag_engine.core.vector_store import get_qdrant_storage

        storage = get_qdrant_storage()
        health["connected"] = True
        health["storage_mode"] = storage.mode
        health["documents_indexed"] = storage.count()
    except Exception as exc:  # noqa: BLE001 - health must never raise
        logger.warning("Qdrant health check failed: %s", exc)

    return HealthResponse(
        status="healthy" if health["connected"] else "degraded",
        qdrant_connected=health["connected"],
        storage_mode=health["storage_mode"],
        documents_indexed=health.get("documents_indexed", 0),
        collection=settings.qdrant_collection,
        embed_dim=settings.effective_embed_dim,
        uptime_seconds=round(time.time() - START_TIME, 2),
        version="0.2.0",
    )
