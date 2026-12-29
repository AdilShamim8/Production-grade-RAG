# Verified Gap Register

**Version:** 2026-12-28 v1 (source-level audit, Phase One)
**Legend:** status `verified` = reproduced or directly evidenced in source;
`suspected` = reasoned, not yet reproduced; `proposed` = improvement idea, not
a defect; `blocked` = cannot be resolved in this mission.

Priority: P0 = broken/blocks core function; P1 = correctness/reliability gap;
P2 = hardening/docs/debt.

---

## G-001 — rag-engine package cannot be imported (P0, verified)

**Evidence:** `rag-engine/src/rag_engine/api/routes/documents.py` line 3
imports `RAGChain` from `rag_engine.core.rag_chain`, but
`core/rag_chain.py` is a byte-for-byte copy of `core/vector_store.py` and
contains only `VectorStoreManager`. `RAGChain` does not exist anywhere in
the package. `api/routes/query.py` line 3 imports `rag_chain` (a singleton)
which also does not exist.

**Impact:** `from rag_engine.api.app import create_app` (and therefore
`import rag_engine`, the documented `uvicorn rag_engine.api.app:app` run
command, and every API test) fails with `ImportError` before any request is
served.

**Files:** `rag-engine/src/rag_engine/api/routes/documents.py`,
`rag-engine/src/rag_engine/api/routes/query.py`,
`rag-engine/src/rag_engine/core/rag_chain.py`.

## G-002 — route imports reference schemas that do not exist (P0, verified)

**Evidence:** `documents.py` imports `IngestDocumentRequest` and
`RAGUpsertResult` from `rag_engine.models.schemas`; that module defines
`DocumentUploadResponse`, `QueryRequest`, `QueryResponse`, `HealthResponse`
only. (`RAGUpsertResult` exists in the *root* `custom_types.py`, not here.)

**Impact:** same import-time failure as G-001 even if G-001 alone were fixed.

## G-003 — `embeddings.py` imports `get_settings` which is undefined (P0, verified)

**Evidence:** `core/embeddings.py` line 3: `from rag_engine.config import
get_settings` — `config.py` defines only a module-level `settings` singleton
and no `get_settings` function.

## G-004 — importing the package requires a secret (P0, verified)

**Evidence:** `config.py` declares `openai_api_key: str = Field(...)` with no
default and executes `settings = Settings()` at import time. Without
`OPENAI_API_KEY` in the environment, *any* import of `rag_engine.config`
raises `ValidationError`. `rag_engine/__init__.py` immediately imports
`api.app`, which imports `config` — so `import rag_engine` itself requires
the secret.

**Impact:** clean-install imports, `pip install` test flows and CI collection
all fail without credentials.

## G-005 — code imports packages absent from declared dependencies (P0, verified)

**Evidence:** `core/document_loader.py` imports
`langchain_community`, `langchain_text_splitters`, `langchain_core`;
`core/vector_store.py` imports `langchain_qdrant`, `langchain_openai`.
None of these appear in `rag-engine/pyproject.toml` (which instead declares
`llama-index-*`, unused by this code).

**Impact:** after the documented `pip install -e ".[dev]"`, the modules fail
with `ModuleNotFoundError` for `langchain_community`.

## G-006 — every packaged test fails (P0, verified)

**Evidence (one per test):**
- `tests/unit/test_document_loader.py` imports `chunk_texts` — no such symbol (`document_loader` defines class `DocumentProcessor`).
- `tests/unit/test_rag_chain.py` imports `RAGQueryResult` from `rag_engine.models.schemas` — not defined there (a differently-named model exists only in root `custom_types.py`, itself carrying the typo `RAQQueryResult`).
- `tests/unit/test_vector_store.py` imports `QdrantVectorStore` and constructs it as `QdrantVectorStore(client=fake, collection="docs", dim=3)` — the actual class is `VectorStoreManager` with a different constructor.
- `tests/integration/test_api.py` asserts health status `"ok"`; `routes/health.py` returns `"healthy"` or `"degraded"`.

**Impact:** `pytest` errors during collection; 0 tests can even run.

## G-007 — CI workflow is inert (mislocated) (P0, verified)

**Evidence:** the only workflow file is
`rag-engine/.github/workflows/ci.yml`. GitHub Actions discovers workflows
exclusively under the *repository root* `.github/workflows/`. GitHub API
confirms 0 workflow runs ever. `doc.md` § 8.3 claims the opposite.

## G-008 — packaged UI calls paths the API does not serve (P1, verified)

**Evidence:** `rag-engine/src/rag_engine/ui/streamlit_app.py` posts to
`http://127.0.0.1:8000/documents/ingest` and `/query`, while `create_app()`
mounts the routers under `/api/v1/documents` and `/api/v1/query`.

## G-009 — middleware defined but never registered (P1, verified)

**Evidence:** `api/middleware/error_handler.py` (`register_exception_handlers`)
and `api/middleware/logging.py` (`LoggingMiddleware`) are never referenced
by `api/app.py` `create_app()`. Dead code; requests are unlogged and
unhandled exceptions bypass the custom handler.

## G-010 — Makefile targets reference uninstalled tools (P1, verified)

**Evidence:** `make test` uses `--cov` (pytest-cov not in `dev` extras);
`make lint` runs `mypy` (not in `dev` extras).

## G-011 — root `custom_types.py` typing defects (P1, partially verified)

**Evidence:** `RAGChunkAndSrc.source_id: str = None` — implicit-Optional
annotation. Reproduced at baseline: current Pydantic (2.14) tolerates it at
import time rather than raising, but it is invalid typing (rejected by
strict type checkers, deprecated implicit-Optional form);
`RAQQueryResult` is a typo'd, unused model and its name differs from every
consumer's expectation (`RAGQueryResult` in packaged tests).

## G-012 — unsafe upload handling in root Streamlit app (P1, verified)

**Evidence:** `streamlit_app.py::save_uploaded_pdf` writes
`uploads_dir / file.name` with no filename sanitization (path-separator
content is attacker-controlled), no size limit, and no PDF magic-byte
verification (uploader `type=["pdf"]` checks extension only client-side).

## G-013 — no document deletion, replacement, or stale-cleanup (P1, verified)

**Evidence:** `vector_db.py` `QdrantStorage` exposes only `upsert` and
`search`. Point IDs are `uuid5(NAMESPACE_URL, f"{source_id}:{i}")`. If a
document is re-ingested with fewer chunks than before, points with old
higher indexes remain, so stale fragments stay retrievable forever. No API
or UI path can ever remove a document.

## G-014 — no page-level provenance (P1, verified)

**Evidence:** ingestion payloads carry only `{"source", "text"}`. Although
the reader yields per-page text, page identifiers are not propagated, so
citations cannot reference a page. rag-engine's schemas *declare* `page`
fields that nothing populates.

## G-015 — no content-hash duplicate detection (P1, verified)

**Evidence:** re-uploading a byte-identical PDF re-parses, re-embeds and
re-upserts. No SHA-256 of content is computed anywhere in the root app
(rag-engine's `compute_hash` exists but is unreachable via any working
code path).

## G-016 — embedding-space mismatch is unguarded (P1, verified)

**Evidence:** collection is created with `dim` from env on first use;
switching `EMBED_PROVIDER`/`EMBED_DIM` afterwards (768 ↔ 3072) points at an
existing collection with the old dimension. Nothing validates vector
dimension against the live collection before writes or queries; Qdrant
raises opaque errors at query time.

## G-017 — fallback answers are not labeled as fallback (P1, verified)

**Evidence:** `main.py::generate_answer` silently returns
`_local_answer(...)` (extractive snippets) when Ollama fails; the API
responses contain no mode/degraded field, so a client cannot distinguish a
model-generated answer from a deterministic extraction. The Streamlit UI
renders both identically.

## G-018 — no abstention on insufficient evidence (P1, verified)

**Evidence:** `_evidence_only_answer` always emits snippets (falls back to
"the first chunk" when scores are 0); local-query endpoints answer with
`contexts[0][:900]` verbatim whenever anything at all is retrieved,
regardless of relevance.

## G-019 — no application-level idempotency for ingestion events (P1, verified)

**Evidence:** the Inngest function relies solely on SDK `rate_limit`/
`throttle` (per source, 4h window) for duplicate suppression. A duplicate
event outside the window, or any replay, re-runs embedding + upsert; there
is no content-hash check or status check before work. No duplicate-safe
guarantee is documented or tested.

## G-020 — root application has zero tests and zero CI (P0, verified)

**Evidence:** repository tree contains tests only under `rag-engine/tests`
(all failing, G-006); no root-level test suite; no root `.github/workflows`.

## G-021 — no license selected (P2, verified)

**Evidence:** GitHub API `license: null`; no LICENSE file. Repository cannot
be described as openly licensed; a decision document is required
(delivered: `docs/decisions/licensing.md`).

## G-022 — documented capabilities that do not exist (P1, verified)

**Evidence:** `doc.md` promises token tracking, latency monitoring,
"streaming chunking" for 200 MB PDFs, and CI enforcement; none are
implemented anywhere in the tree. README "production showcase" framing
amplifies the unsupported claims.

## G-023 — no request IDs, structured logging, or redaction (P2, verified)

**Evidence:** root app uses default `logging` calls; no request/job IDs
propagate; no redaction of keys; rag-engine logger writes plain lines.

## G-024 — CORS default `["*"]` in packaged config (P2, verified)

**Evidence:** `config.py` `cors_origins: list[str] = ["*"]`.

## G-025 — Docker image installs an empty package (P1, verified)

**Evidence:** `docker/Dockerfile` runs `pip install --no-cache-dir .` after
copying **only** `pyproject.toml` (no `src/`), then copies `src/` afterwards.
The wheel built at install time therefore contains no modules; the final
`CMD uvicorn rag_engine.api.app:app` imports from site-packages, where the
package is empty → container cannot start. Build order inversion of the
standard layer-caching pattern.

## G-026 — `.python-version` disagrees with dependency floor (P2, verified)

**Evidence:** `.python-version` = `3.13`; root `pyproject.toml` requires
`>=3.12`; rag-engine requires `>=3.11`. Cosmetic inconsistency for
contributors.

## G-027 — root project metadata is a placeholder (P2, verified)

**Evidence:** root `pyproject.toml` `description = "Add your description
here"`; no dev extras; no lint/test tool config; no build backend (uv-style
app project, not installable as a package).

## G-028 — provider logic duplicated across three files and two stacks (P1, verified)

**Evidence:** `_ollama_headers` is copy-pasted in `main.py`,
`data_loader.py`, `streamlit_app.py`; embedding provider selection logic is
duplicated between root `data_loader.py` and (aspirational)
rag-engine; ranking/answer logic lives only in `main.py` and is not shared
with the packaged API. This is the consolidation gap the architecture
workstream resolves.

## G-029 — ingest accepts arbitrary filesystem paths (P0 security, verified)

**Evidence:** `POST /api/local-ingest` takes `pdf_path` from the request
body and reads it with no allowlist or containment check; the Inngest event
`rag/ingest_pdf` carries `pdf_path` from the client the same way. Any
unauthenticated caller can point the parser at arbitrary files on the host
(local file inclusion into the index).

## G-030 — inconsistent Ollama defaults (P2, verified)

**Evidence:** `streamlit_app.py` defaults `OLLAMA_BASE_URL` to
`https://api.ollama.com` while `data_loader.py`/`main.py` default to
`http://127.0.0.1:11434`; the UI override silently repoints the embedding
path used elsewhere.

## G-031 — search ignores source scope at the Qdrant layer (P1, verified)

**Evidence:** `_search_contexts` filters by `source` only *after* fetching
raw results in Python; no payload filter is pushed to Qdrant, so top-K is
consumed by other documents before source filtering (correctness bug when
multiple documents are indexed: the hinted document may be pushed out of the
result window entirely).

## G-032 — rag-engine `similarity_threshold` conflated with distance (P1, verified)

**Evidence:** packaged `search` filters `score >= threshold` on
`similarity_search_with_score` scores, which in langchain-qdrant are
*distance* metrics (lower = closer for L2; COSINE score semantics differ
again). Filter direction is wrong or meaningless depending on backend —
never exercised by any passing test (all tests fail, G-006).

---

## Workstream mapping (leading item per workstream; full plans in ADRs)

| Workstream | Gaps addressed |
|---|---|
| A — Audit & recovery | G-007, G-020, G-021, G-022, G-026 |
| B — Architecture | G-001..G-005, G-008, G-009, G-028, G-032, G-024 |
| C — Ingestion & lifecycle | G-012, G-013, G-014, G-015, G-016, G-029, G-031 |
| D — Retrieval & generation | G-017, G-018, G-031 |
| E — Durable execution | G-019 |
| F — Security | G-012, G-024, G-029 |
| G — Evaluation | new capability |
| H — Observability | G-023 |
| I — Streamlit | G-017 (labeling), G-013 (doc management) |
| J — Testing & release | G-006, G-010, G-025, G-027 |
