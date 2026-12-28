"""Durable-execution state: ingestion job registry and error classification.

Inngest gives retry/dedup machinery, but the platform cannot know this
application's semantics. This module provides the application-level
guarantees the durability workstream requires:

- **Duplicate events.** A deterministic event id (uuid5 of
  source_id + content hash) plus a persisted job registry means the same
  ingest event delivered twice executes its work once (or is skipped as
  a duplicate) rather than double-embedding.
- **Execution status.** Every job transitions
  pending → processing → indexed | failed and survives process restarts
  (atomic JSON persistence).
- **Error classification.** Validation/parsing errors are *permanent*
  (raise ``NonRetriableError`` upstream so the platform stops retrying);
  network/provider timeouts are *transient* (retry-safe).
- **Tombstones.** Deleting a document during an in-flight ingestion marks
  a tombstone; the upsert step refuses to re-create the deleted
  document.

Honest guarantee statement: this is **at-least-once with idempotent
effects** (stable uuid5 point ids, upserts, stale-cleanup), not
exactly-once — re-running a step overwrites the same point ids rather
than duplicating them.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

PERMANENT_ERRORS = (
    FileNotFoundError,
    ValueError,
    LookupError,
)


class JobStatus:
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


@dataclass
class JobRecord:
    job_id: str
    source_id: str
    source_path: str | None = None
    content_hash: str | None = None
    status: str = JobStatus.PENDING
    error: str | None = None
    permanent: bool = False
    attempts: int = 0
    ingested: int | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


def deterministic_event_id(source_id: str, content_hash: str) -> str:
    """Stable event id: same source + same bytes → same platform event."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ingest:{source_id}:{content_hash}"))


def classify_error(exc: Exception) -> str:
    """Classify an ingestion error as 'permanent' or 'transient'.

    Permanent errors (bad files, validation, path escapes) will never
    succeed on retry — the workflow must fail fast. Transient errors
    (timeouts, connection failures) are retry-safe.
    """
    from rag_engine.core.document_loader import DocumentLoadError
    from rag_engine.security.uploads import UploadValidationError

    if isinstance(exc, (UploadValidationError, DocumentLoadError, FileNotFoundError)):
        return "permanent"
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        # OSError overlaps FileNotFoundError; order matters, so filter first.
        if isinstance(exc, FileNotFoundError):
            return "permanent"
        return "transient"
    if isinstance(exc, PERMANENT_ERRORS):
        return "permanent"
    name = type(exc).__name__.lower()
    if any(marker in name for marker in ("timeout", "connection", "temporarily")):
        return "transient"
    return "unknown"


class IngestionStatusStore:
    """JSON-file-backed job registry with atomic persistence."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            path = os.getenv("RAG_STATUS_FILE", "ingestion_status.json")
        self.path = Path(path)
        self._cache: dict[str, JobRecord] | None = None
        self._tombstones: dict[str, str | None] | None = None

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict[str, JobRecord]:
        if self._cache is not None:
            return self._cache
        records: dict[str, JobRecord] = {}
        tombstones: dict[str, str | None] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                for job_id, payload in raw.get("jobs", {}).items():
                    records[job_id] = JobRecord(**payload)
                raw_tombstones = raw.get("tombstones")
                if isinstance(raw_tombstones, dict):
                    tombstones = {
                        str(k): (v if isinstance(v, str) else None)
                        for k, v in raw_tombstones.items()
                    }
                else:  # legacy list form
                    tombstones = {str(t): None for t in raw_tombstones or []}
            except (json.JSONDecodeError, TypeError):
                # A corrupt registry must not take ingestion down; start
                # fresh — the index itself remains the source of truth.
                records = {}
        self._cache = records
        self._tombstones = tombstones
        return records

    def _save(self) -> None:
        records = self._load()
        payload = {
            "jobs": {job_id: asdict(record) for job_id, record in records.items()},
            "tombstones": dict(self._tombstones or {}),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _update(self, record: JobRecord) -> JobRecord:
        record.updated_at = time.time()
        self._load()[record.job_id] = record
        self._save()
        return record

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def start(
        self,
        job_id: str,
        source_id: str,
        content_hash: str | None = None,
        source_path: str | None = None,
    ) -> JobRecord:
        """Create or resume a job. Duplicate job ids return the record."""
        records = self._load()
        existing = records.get(job_id)
        if existing is not None:
            existing.attempts += 1
            existing.content_hash = content_hash or existing.content_hash
            if source_path:
                existing.source_path = source_path
            if existing.status != JobStatus.INDEXED:
                existing.status = JobStatus.PROCESSING
            return self._update(existing)
        record = JobRecord(
            job_id=job_id,
            source_id=source_id,
            source_path=source_path,
            content_hash=content_hash,
            status=JobStatus.PROCESSING,
            attempts=1,
        )
        return self._update(record)

    def succeed(self, job_id: str, ingested: int) -> JobRecord | None:
        records = self._load()
        record = records.get(job_id)
        if record is None:
            return None
        record.status = JobStatus.INDEXED
        record.ingested = ingested
        record.error = None
        return self._update(record)

    def fail(self, job_id: str, error: str, permanent: bool = False) -> JobRecord | None:
        records = self._load()
        record = records.get(job_id)
        if record is None:
            return None
        record.status = JobStatus.FAILED
        record.error = error[:500]
        record.permanent = permanent
        return self._update(record)

    def note_error(self, job_id: str, error: str) -> JobRecord | None:
        """Record a transient error while keeping the job recoverable
        (status stays processing so a retry can heal it)."""
        records = self._load()
        record = records.get(job_id)
        if record is None:
            return None
        record.error = error[:500]
        return self._update(record)

    def get(self, job_id: str) -> JobRecord | None:
        return self._load().get(job_id)

    def list_jobs(self) -> list[JobRecord]:
        return sorted(self._load().values(), key=lambda r: -r.updated_at)

    def stale_processing(self, older_than_s: float = 0.0) -> list[JobRecord]:
        now = time.time()
        return [
            r
            for r in self._load().values()
            if r.status == JobStatus.PROCESSING
            and now - r.updated_at > older_than_s
        ]

    # ------------------------------------------------------------------
    # tombstones (delete-during-ingest races)
    # ------------------------------------------------------------------

    def tombstone(self, source_id: str, content_hash: str | None = None) -> None:
        """Mark the source deleted — in-flight ingestion must abort.

        The tombstone records the hash of the deleted content: platform
        replays of the deleted content stay blocked, while a deliberate
        re-upload of *different* content proceeds (new user intent).
        """
        self._load()
        self._tombstones[source_id] = content_hash
        self._save()

    def is_tombstoned(self, source_id: str, content_hash: str | None = None) -> bool:
        self._load()
        if source_id not in (self._tombstones or {}):
            return False
        deleted_hash = self._tombstones[source_id]
        if deleted_hash is None or content_hash is None:
            return True  # unscoped tombstone blocks everything
        return deleted_hash == content_hash

    def clear_tombstone(self, source_id: str) -> None:
        """Explicit fresh-upload intent clears the tombstone."""
        self._load()
        if source_id in self._tombstones:
            del self._tombstones[source_id]
            self._save()
