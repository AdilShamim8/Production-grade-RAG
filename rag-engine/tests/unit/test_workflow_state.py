"""Workflow state store: persistence, lifecycle, tombstones, classification."""

from __future__ import annotations

import json

from rag_engine.core.document_loader import DocumentLoadError
from rag_engine.core.workflow_state import (
    IngestionStatusStore,
    JobStatus,
    classify_error,
    deterministic_event_id,
)
from rag_engine.security.uploads import UploadValidationError


def test_store_roundtrip(tmp_path):
    path = tmp_path / "status.json"
    store = IngestionStatusStore(path)
    store.start("job1", "doc.pdf", "hash1")
    store.succeed("job1", 7)

    fresh = IngestionStatusStore(path)  # new instance = simulated restart
    record = fresh.get("job1")
    assert record is not None
    assert record.status == JobStatus.INDEXED
    assert record.ingested == 7
    assert record.attempts == 1


def test_start_increments_attempts_and_resumes_processing(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.start("j", "a.pdf", "h")
    store.succeed("j", 3)
    store.start("j", "a.pdf", "h")
    assert store.get("j").attempts == 2
    # An indexed job stays indexed on replay (idempotent start).
    assert store.get("j").status == JobStatus.INDEXED


def test_fail_permanent_flag(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.start("j", "a.pdf")
    store.fail("j", "boom", permanent=True)
    record = store.get("j")
    assert record.status == JobStatus.FAILED
    assert record.permanent is True
    assert record.error == "boom"


def test_note_error_keeps_processing(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.start("j", "a.pdf")
    store.note_error("j", "transient blip")
    record = store.get("j")
    assert record.status == JobStatus.PROCESSING
    assert record.error == "transient blip"
    assert record.permanent is False


def test_stale_processing_listing(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.start("stuck", "a.pdf")
    store.start("done", "b.pdf")
    store.succeed("done", 1)
    stale = store.stale_processing(older_than_s=0)
    assert [r.job_id for r in stale] == ["stuck"]


def test_tombstone_hash_scoped(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.tombstone("doc.pdf", "hashA")
    assert store.is_tombstoned("doc.pdf", "hashA") is True
    assert store.is_tombstoned("doc.pdf", "hashB") is False
    assert store.is_tombstoned("other.pdf", "hashA") is False


def test_tombstone_unscoped_blocks_all(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.tombstone("doc.pdf")  # no hash known
    assert store.is_tombstoned("doc.pdf", "anything") is True


def test_tombstone_survives_restart(tmp_path):
    path = tmp_path / "s.json"
    store = IngestionStatusStore(path)
    store.tombstone("doc.pdf", "hashA")
    fresh = IngestionStatusStore(path)
    assert fresh.is_tombstoned("doc.pdf", "hashA")


def test_clear_tombstone(tmp_path):
    store = IngestionStatusStore(tmp_path / "s.json")
    store.tombstone("doc.pdf", "h")
    store.clear_tombstone("doc.pdf")
    assert store.is_tombstoned("doc.pdf", "h") is False


def test_atomic_file_is_valid_json(tmp_path):
    path = tmp_path / "s.json"
    store = IngestionStatusStore(path)
    store.start("j", "a.pdf", "h")
    store.tombstone("a.pdf", "h")
    payload = json.loads(path.read_text())
    assert "jobs" in payload and payload["tombstones"]


def test_corrupt_file_recovers_gracefully(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{ this is not json", encoding="utf-8")
    store = IngestionStatusStore(path)
    store.start("j", "a.pdf")
    assert store.get("j").job_id == "j"


def test_classify_error_boundaries():
    assert classify_error(UploadValidationError("x")) == "permanent"
    assert classify_error(DocumentLoadError("x")) == "permanent"
    assert classify_error(FileNotFoundError("x")) == "permanent"
    assert classify_error(TimeoutError("x")) == "transient"
    assert classify_error(ConnectionError("x")) == "transient"
    assert classify_error(RuntimeError("unknown")) == "unknown"


def test_deterministic_event_id():
    assert deterministic_event_id("s", "h") == deterministic_event_id("s", "h")
    assert deterministic_event_id("s", "h1") != deterministic_event_id("s", "h2")
