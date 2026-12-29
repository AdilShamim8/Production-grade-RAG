# ADR-0005: Durability — at-least-once with idempotent effects

**Status:** accepted (2026-12-28)

## Context

Inngest provides platform retries and event dedup, but cannot know this
application's semantics (what counts as a duplicate, which failures are
permanent, what a retry must not corrupt).

## Decision

Application-level idempotency layered on the platform:

- **Deterministic event ids** (uuid5 of source + content hash): the same
  bytes produce the same platform event id.
- **Job registry** persisted atomically (pending/processing/indexed/
  failed, attempts, errors) — survives restarts.
- **Idempotent effects**: stable uuid5 point ids mean re-running any
  step overwrites rather than duplicates; stale-chunk cleanup removes
  shrunk-document fragments; duplicate detection verifies *index
  completeness* (chunk count vs. job record) so a lost write heals on
  retry instead of being mistaken for a duplicate.
- **Error classification**: validation/parsing/path errors raise
  `inngest.NonRetriableError` (fail fast); transient network errors keep
  the job in `processing` for platform retry.
- **Tombstones**: deletes during active ingestion block replays of the
  deleted content hash; deliberate re-uploads of new content proceed.

## Guarantee statement (do not overstate)

**At-least-once with idempotent effects — NOT exactly-once.** A retry
may re-execute a step; the observable state converges because every
effect is idempotent. A crash between upsert and cleanup leaves a window
with mixed old/new chunks healed by re-running ingestion.

Verified by the eight durability scenarios in
`tests/test_durable_execution.py`.
