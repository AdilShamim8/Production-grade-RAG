# Production-Grade RAG Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-f90050?style=flat&logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![CI](https://github.com/AdilShamim8/Production-grade-RAG/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdilShamim8/Production-grade-RAG/actions/workflows/ci.yml)

A production-oriented Retrieval-Augmented Generation engine for PDF
ingestion and grounded Q&A: a root application (Streamlit + FastAPI +
Inngest durable workflows) and a packaged engine (`rag-engine/`) that
now share one implementation of the business logic.

## Capability status — read this first

| Capability | Status | Evidence |
|---|---|---|
| Duplicate-safe ingestion (content hash) | implemented + tested | `rag-engine/tests/integration/test_lifecycle.py` |
| Document replacement + stale-chunk cleanup | implemented + tested | same |
| Deletion excludes docs from retrieval | implemented + tested | same + answer eval (rate 0.00) |
| Durable ingestion with retry classification | implemented + tested (8 scenarios) | `tests/test_durable_execution.py` |
| Owner-scoped document isolation | implemented + tested (single-user default) | `tests/test_security.py` |
| Upload validation (traversal, magic bytes, size) | implemented + tested | `tests/test_security.py` |
| Citations with validation | implemented + tested | `tests/test_query_quality.py` |
| Abstention on insufficient evidence | implemented + tested | same |
| Hybrid retrieval (RRF) | implemented, opt-in, benchmarked (no gain on this corpus) | `evals/reports/` |
| Latency/health/metrics endpoints | implemented + tested | `tests/test_observability_api.py` |
| Load baseline | measured | `evals/reports/*-load-test.json` |
| Hosted-LLM answer quality | **not measured** (needs authorized API access) | reports state this explicitly |
| License | **not selected** — owner decision pending | `docs/decisions/licensing.md` |

## Quick start (any OS, zero cost)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e rag-engine "streamlit>=1.49" "inngest>=0.5.6"
python scripts/quickstart_check.py                  # 15-step guided verification
python -m streamlit run streamlit_app.py            # open http://localhost:8501
```

The quickstart runs the full product loop offline — real PDF upload,
ingestion, grounded query, citation validation, duplicate re-upload,
replacement, deletion, simulated provider failure (labeled fallback),
and the evaluation suite — with zero credentials.

### Full workflow mode (optional)

```bash
# Terminal A: FastAPI backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
# Terminal B: Inngest Dev Server (durable workflows)
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
# Terminal C: UI
python -m streamlit run streamlit_app.py
```

Toggle workflow mode from the UI sidebar; preflight diagnostics show
which services are up and exact startup commands when they are not.

## Architecture

```text
Streamlit UI ──► FastAPI (main.py) ──► rag_engine (canonical engine)
                     │                     ├── documents (lifecycle)
                     │                     ├── retrieval (dense+keyword / RRF hybrid)
                     │                     ├── generation (multi-provider, labeled modes)
                     │                     ├── citations (validated [n] markers)
                     │                     ├── vector_store (Qdrant + embedded fallback)
                     │                     ├── workflow_state (durable job registry)
                     │                     ├── security (uploads, owners, rate limits)
                     │                     └── observability (metrics, redacted logs)
                     └── Inngest durable functions (idempotent steps)
                          qdrant (remote or embedded)     LLM/embedding providers
```

- Root modules (`data_loader.py`, `vector_db.py`, `custom_types.py`) are
  compatibility wrappers over the engine (ADR-0002).
- The packaged API (`rag-engine`) serves the same engine under
  `/api/v1` with its own app factory.

Decisions: `docs/decisions/` · Audit and gaps: `docs/audit/` ·
Threat model: `docs/security/threat-model.md` · Runbook:
`docs/runbooks/operations.md`.

## Configuration

Copy `.env.example` to `.env`. Key groups: providers (LLM/embedding),
Qdrant (remote URL or embedded path), ingestion (chunking, upload
limits), retrieval (strategy, top-k, context budget), security
(`RAG_ALLOWED_INGEST_DIRS`, `RAG_TRUSTED_OWNER_HEADER`,
`RAG_RATE_LIMIT_RPM`), observability.

## Evaluation

```bash
python evals/run_retrieval_eval.py   # strategy + chunking benchmarks
python evals/run_answer_eval.py       # abstention, citations, injection, lifecycle
```

Measured results and honest limitations live in
`evals/reports/` (see the benchmark report). Deterministic local runs
measure pipeline behavior — never reported as model quality.

## Testing & CI

```bash
pytest tests/               # root application suite (offline)
cd rag-engine && pytest     # engine suite (offline)
ruff check .                # lint (engine: cd rag-engine && ruff check src tests)
```

CI (`.github/workflows/ci.yml`) runs both suites on every push and PR.

## Docker (packaged API)

```bash
cd rag-engine && docker compose -f docker/docker-compose.yml up --build
```

Launches Qdrant + the packaged API with health checks. (Validated
statically in this environment; a Docker daemon is required to build.)

## Deployment notes

- Live app: https://grade-rag.streamlit.app/ (unchanged by this work).
- Single-user by default; see `SECURITY.md` before exposing any port.
- No license yet: all rights reserved until the owner selects one.

---

Built for real-world RAG operations by Adil Shamim.
