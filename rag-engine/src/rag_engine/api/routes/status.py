"""Status routes (packaged API): health already in health.py; here live
readiness, metrics and durable ingestion job status — parity with the
root application's observability surface."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from rag_engine.core.workflow_state import IngestionStatusStore
from rag_engine.observability.metrics import metrics

router = APIRouter(tags=["status"])


@router.get("/readiness")
async def readiness():
    """Can the app serve queries right now."""
    try:
        from rag_engine.core.vector_store import get_qdrant_storage

        storage = get_qdrant_storage()
        storage.count()
        return {"ready": True, "storage_mode": storage.mode}
    except Exception as exc:  # noqa: BLE001 - readiness must not raise
        return {"ready": False, "reason": str(exc)[:200]}


@router.get("/metrics")
async def metrics_snapshot():
    """Process-lifetime latency/call metrics (in-process only)."""
    return metrics.snapshot()


@router.get("/ingestions")
async def list_ingestions(stale_only: bool = False):
    store = IngestionStatusStore()
    records = store.stale_processing() if stale_only else store.list_jobs()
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
            }
            for r in records
        ]
    }


@router.get("/ingestions/{job_id}")
async def get_ingestion(job_id: str):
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
    }
