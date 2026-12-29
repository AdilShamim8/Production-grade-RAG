# AGENTS.md — engineering guidance for agents working in this repository

## What this repository is

A production-oriented RAG document intelligence engine: a root flat
application (Streamlit UI + FastAPI + Inngest durable workflows) and a
packaged engine (`rag-engine/`) that share ONE implementation of the
business logic. Read `docs/architecture/overview.md` first.

## Ground rules

1. **Never fabricate results.** Every number in `evals/reports/` must
   come from an execution; regenerate with the documented commands.
   Deterministic local runs are pipeline measurements, never model
   quality.
2. **Honesty contract (ADR-0004).** Any answer surface must carry its
   mode (model/extractive/fallback) and abstain rather than quote
   irrelevant evidence. Do not remove mode labels to "clean up" APIs.
3. **One implementation.** Business logic goes in `rag_engine`; root
   modules stay thin wrappers. Do not fork logic back into the flat app.
4. **Tests are hermetic.** No network, no credentials, no order
   dependence: use the conftest environment isolation (local providers,
   embedded Qdrant, per-test status files). Reset singletons when you
   add them — see `tests/conftest.py`.
5. **Durable semantics (ADR-0005).** At-least-once with idempotent
   effects; exactly-once must never be claimed.
6. **No license exists.** Nothing may be described as open-licensed
   until the owner selects one (`docs/decisions/licensing.md`).

## Working loops

- Verify: `pytest tests/` (root), `cd rag-engine && pytest`, then
  `ruff check .` / `ruff check src tests`.
- Evaluate: `python evals/run_retrieval_eval.py`,
  `python evals/run_answer_eval.py`, `python scripts/quickstart_check.py`.
- Push protocol: small coherent commits with evidence in the message;
  verify the remote SHA after pushing; CI runs both suites on every
  push.

## Landmines

- Embedded Qdrant locks its path per process — tests need per-test
  `QDRANT_PATH`, never a shared one.
- `get_settings()` reads the environment fresh on every call (runtime
  `.env` updates from the UI must keep working) — do not cache settings.
- The query cache must be invalidated on every write path.
- `qdrant-client` 1.15+ uses `query_points(query=...)` — the old
  `query_vector` kwarg raises.
- Windows paths in uploads are sanitized by
  `rag_engine.security.uploads.sanitize_filename`; never write raw
  client filenames.
