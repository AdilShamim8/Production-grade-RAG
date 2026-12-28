# ADR-0002: Canonical engine consolidation

**Status:** accepted (2026-12-28)
**Context:** Workstream B — architecture consolidation (gaps G-028, G-001..G-005)

## Context

The repository carried two parallel implementations of the same RAG
domain logic:

1. The **root flat application** (`main.py`, `data_loader.py`,
   `vector_db.py`, `custom_types.py`, `streamlit_app.py`) — the live,
   working code path behind the deployed Streamlit app.
2. The **packaged `rag-engine/`** — a structured FastAPI project that
   was committed broken (routes importing classes that never existed,
   missing dependencies, all tests failing; see ADR-0001-adjacent gap
   register G-001..G-006) and had never run once.

Provider logic was duplicated across `main.py`, `data_loader.py`,
`streamlit_app.py`, and a *third* variant (langchain-flavored) inside
rag-engine that shared no code with either.

## Decision

The `rag-engine/src/rag_engine` package becomes the **canonical engine**
for all domain logic: configuration, schemas, document loading/chunking,
embeddings, vector storage, retrieval ranking, generation routing,
document lifecycle, upload safety.

The root application becomes a **composition layer**: `main.py` keeps its
endpoints and Inngest workflows but delegates to engine services;
`data_loader.py`, `vector_db.py`, and `custom_types.py` become thin
compatibility wrappers re-exporting engine symbols so every historical
import keeps working.

Import resolution: `engine_bootstrap.py` adds
`rag-engine/src` to `sys.path` only when `rag_engine` is not already
importable — a pip-installed engine always wins. This keeps the flat
"clone and run" workflow (`streamlit run streamlit_app.py`) working
without installation, while allowing proper installs.

## Alternatives considered

- **Rewrite the root app to depend on rag-engine via a path dependency in
  pyproject.** Rejected as primary mechanism: `uv.lock` regeneration
  cannot be verified against the deployed Streamlit build here, and the
  bootstrap achieves the same import resolution with zero deployment
  surface change. The path dependency remains a future option.
- **Keep two independent implementations "in sync by discipline".**
  Rejected: it is the exact status quo that produced a broken package
  invisible to CI.
- **Make the root app import the packaged API app and proxy to it.**
  Rejected: two FastAPI servers for one product doubles operational
  failure modes; the engine-as-library composition keeps one server.

## Consequences

- One implementation of ranking/generation/embedding to test and evolve;
  both entry points (root app and packaged API) consume it.
- The packaged API and the root API can drift only in *composition*, not
  in *business logic*; equivalent configurations produce equivalent
  results (verified by test parity suites).
- Wrappers add one import hop for legacy consumers — accepted.
- The engine must stay import-safe without credentials (ADR consequence:
  no import-time Settings() instantiation) — enforced by tests.
