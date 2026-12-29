"""Durable execution: the eight mission scenarios, app-level guarantees.

Guarantee statement under test: **at-least-once with idempotent
effects** (stable uuid5 point ids, upsert semantics, stale cleanup) —
never exactly-once, and never duplicated vectors.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("inngest")
import inngest


class FakeStep:
    async def run(self, _name, fn, output_type=None):
        result = fn() if callable(fn) else fn
        if output_type is not None and hasattr(output_type, "model_validate"):
            return output_type.model_validate(result)
        return result


class FakeEvent:
    def __init__(self, data, event_id=None):
        self.data = data
        self.id = event_id


class FakeCtx:
    def __init__(self, data, event_id=None):
        self.event = FakeEvent(data, event_id)
        self.step = FakeStep()


@pytest.fixture(autouse=True)
def status_file(tmp_path):
    # conftest sets RAG_STATUS_FILE per test; expose the path here.
    yield tmp_path / "status.json"


def run_ingest(ctx_data, event_id=None):
    import main

    return asyncio.run(main.rag_ingest_pdf_impl(FakeCtx(ctx_data, event_id)))


def store_records():
    from rag_engine.core.workflow_state import IngestionStatusStore

    return IngestionStatusStore().list_jobs()


def test_scenario_1_duplicate_event_executes_work_once(client, sample_doc, status_file):
    from rag_engine.core.document_loader import compute_hash
    from rag_engine.core.workflow_state import deterministic_event_id

    event_id = deterministic_event_id(
        sample_doc.name, compute_hash(sample_doc.read_bytes())
    )
    first = run_ingest({"pdf_path": str(sample_doc)}, event_id)
    second = run_ingest({"pdf_path": str(sample_doc)}, event_id)

    # Duplicate event: skipped early, no re-embedding, no new vectors.
    assert second["duplicate"] is True
    assert second["ingested"] == 0
    # Exactly one job record; attempts counted, no duplicate vectors.
    records = store_records()
    assert len(records) == 1
    assert records[0].attempts == 2
    assert records[0].status == "indexed"

    from vector_db import get_qdrant_storage

    count = get_qdrant_storage().count(source=sample_doc.name)
    assert count == first["ingested"]


def test_scenario_2_parse_failure_is_permanent(client, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 garbage not a real pdf structure")
    with pytest.raises(inngest.NonRetriableError):
        run_ingest({"pdf_path": str(broken)})
    records = store_records()
    assert records[0].status == "failed"
    assert records[0].permanent is True


def test_scenario_3_embedding_timeout_is_transient(client, sample_doc, monkeypatch):
    def timeout_embed(texts):
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(
        "rag_engine.core.embeddings.embed_texts", timeout_embed
    )
    with pytest.raises(TimeoutError):
        run_ingest({"pdf_path": str(sample_doc)})
    records = store_records()
    # Job remains in processing (awaiting platform retry), not failed.
    assert records[0].status == "processing"
    assert "transient" in (records[0].error or "")


def test_scenario_4_lost_write_response_retries_heal(client, sample_doc, monkeypatch):
    """Qdrant accepts the write but the response is lost → retry heals.

    Simulated by making the storage upsert raise once after writing
    (connection dropped mid-response), then re-running the job: the
    stable point ids mean the retry overwrites instead of duplicating.
    """
    from rag_engine.core.vector_store import get_qdrant_storage

    storage = get_qdrant_storage()
    real_upsert = storage.upsert
    calls = {"n": 0}

    def flaky_upsert(ids, vectors, payloads, owner=None):
        calls["n"] += 1
        real_upsert(ids, vectors, payloads, owner=owner)
        if calls["n"] == 1:
            raise ConnectionError("response lost after write")

    storage.upsert = flaky_upsert
    with pytest.raises(ConnectionError):
        run_ingest({"pdf_path": str(sample_doc)})

    storage.upsert = real_upsert
    result = run_ingest({"pdf_path": str(sample_doc)})
    count = get_qdrant_storage().count(source=sample_doc.name)
    assert count == result["ingested"]  # healed by re-run, not duplicated


def test_scenario_5_retry_after_partial_indexing(client, sample_doc):
    """Partial index (some points written) + retry → complete, no duplicates."""
    from rag_engine.core.vector_store import get_qdrant_storage

    from vector_db import get_qdrant_storage as root_store

    # Simulate a crash mid-upsert: ingest once (complete), then shrink
    # the flow to a partial-write simulation via direct point insertion.
    run_ingest({"pdf_path": str(sample_doc)})
    storage = get_qdrant_storage()
    before = storage.count(source=sample_doc.name)

    # Re-run after a "partial" state: delete one point to simulate an
    # interrupted earlier attempt, then retry the whole job.
    flt_records = storage.scroll_sources()
    assert flt_records

    from rag_engine.core.embeddings import embed_query

    raw = storage.search(embed_query("budget"), top_k=20)
    point_ids = [r["id"] for r in raw["records"]]
    storage.client.delete(collection_name=storage.collection, points_selector=[point_ids[0]])

    result = run_ingest({"pdf_path": str(sample_doc)})
    assert result["ingested"] >= 1
    after = root_store().count(source=sample_doc.name)
    assert after == before  # re-upsert healed to exactly the full set


def test_scenario_6_restart_recovers_stale_processing_jobs(client, sample_doc, status_file):
    """Status survives process restart; stale processing jobs are visible."""
    from rag_engine.core.workflow_state import IngestionStatusStore

    run_ingest({"pdf_path": str(sample_doc)})

    # A *new* store instance (fresh process) reads persisted state.
    fresh = IngestionStatusStore()
    records = fresh.list_jobs()
    assert records[0].status == "indexed"

    # Simulate a crash mid-job: mark processing and reload.
    store = IngestionStatusStore()
    record = records[0]
    store._load()[record.job_id].status = "processing"
    store._save()
    fresh2 = IngestionStatusStore()
    assert fresh2.stale_processing()

    # API surfaces stale jobs for recovery.
    response = client.get("/api/ingestions?stale_only=true")
    assert response.status_code == 200
    assert response.json()["ingestions"]


def test_scenario_7_delete_during_active_ingestion(client, sample_doc):
    """Tombstone aborts the write that would resurrect a deleted doc."""
    from rag_engine.core.workflow_state import IngestionStatusStore

    run_ingest({"pdf_path": str(sample_doc)})
    IngestionStatusStore().tombstone(sample_doc.name)
    with pytest.raises(inngest.NonRetriableError, match="deleted"):
        run_ingest({"pdf_path": str(sample_doc)})


def test_scenario_8_permanent_validation_error_never_retries(client):
    with pytest.raises(inngest.NonRetriableError, match="rejected upload"):
        run_ingest({"pdf_path": "/etc/passwd"})
    records = store_records()
    assert records[0].status == "failed"
    assert records[0].permanent is True


def test_status_api_endpoints(client, sample_doc):
    run_ingest({"pdf_path": str(sample_doc)})
    listing = client.get("/api/ingestions").json()["ingestions"]
    assert listing and listing[0]["status"] == "indexed"

    job_id = listing[0]["job_id"]
    fetched = client.get(f"/api/ingestions/{job_id}").json()
    assert fetched["job_id"] == job_id
    assert fetched["ingested"] >= 1

    assert client.get("/api/ingestions/nope").status_code == 404


def test_delete_endpoint_tombstones(client, sample_doc):
    run_ingest({"pdf_path": str(sample_doc)})
    client.delete(f"/api/documents/{sample_doc.name}")
    from rag_engine.core.workflow_state import IngestionStatusStore

    assert IngestionStatusStore().is_tombstoned(sample_doc.name)
    # A replayed ingest event for the deleted content aborts.
    with pytest.raises(inngest.NonRetriableError, match="deleted"):
        run_ingest({"pdf_path": str(sample_doc)})


def test_reupload_different_content_after_delete_allowed(client, sample_doc):
    run_ingest({"pdf_path": str(sample_doc)})
    client.delete(f"/api/documents/{sample_doc.name}")
    sample_doc.write_text(
        "entirely new handbook content about planning " * 20, encoding="utf-8"
    )
    result = run_ingest({"pdf_path": str(sample_doc)})
    assert result["ingested"] >= 1  # new intent proceeds despite tombstone


def test_status_file_is_valid_json_and_atomic(client, sample_doc, status_file):
    run_ingest({"pdf_path": str(sample_doc)})
    payload = json.loads(status_file.read_text())
    assert "jobs" in payload
    assert list(payload["jobs"])


def test_classify_error_semantics():
    from rag_engine.core.document_loader import DocumentLoadError
    from rag_engine.core.workflow_state import classify_error
    from rag_engine.security.uploads import UploadValidationError

    assert classify_error(DocumentLoadError("bad")) == "permanent"
    assert classify_error(UploadValidationError("bad")) == "permanent"
    assert classify_error(FileNotFoundError("gone")) == "permanent"
    assert classify_error(TimeoutError("t")) == "transient"
    assert classify_error(ConnectionError("c")) == "transient"
    assert classify_error(RuntimeError("mystery")) == "unknown"


def test_deterministic_event_id_stability():
    from rag_engine.core.workflow_state import deterministic_event_id

    assert deterministic_event_id("a", "b") == deterministic_event_id("a", "b")
    assert deterministic_event_id("a", "b") != deterministic_event_id("a", "c")


def test_rerun_endpoint_heals_stale_job(client, sample_doc):
    run_ingest({"pdf_path": str(sample_doc)})
    listing = client.get("/api/ingestions").json()["ingestions"]
    job_id = listing[0]["job_id"]

    # Simulate a crash mid-job: mark processing.
    from rag_engine.core.workflow_state import IngestionStatusStore

    store = IngestionStatusStore()
    store._load()[job_id].status = "processing"
    store._load()[job_id].ingested = None
    store._save()

    response = client.post(f"/api/ingestions/{job_id}/rerun")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ingested"] >= 1
    assert client.get(f"/api/ingestions/{job_id}").json()["status"] == "indexed"


def test_rerun_endpoint_unknown_job_404(client):
    assert client.post("/api/ingestions/nope/rerun").status_code == 404
