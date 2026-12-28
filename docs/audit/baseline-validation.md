# Baseline Validation Record

**Date:** 2026-12-28
**Environment:** fresh clone; Python 3.12.16; clean venv; Linux x86_64.
**Commands executed:** the exact documented baseline commands from the
repository README/Makefile, plus root-app import checks.

## 1. rag-engine documented baseline

```bash
cd rag-engine
python -m pip install -e ".[dev]"
pytest
ruff check src tests
```

### `pip install -e ".[dev]"`

Succeeds (installs fastapi, llama-index-*, openai, pydantic, qdrant-client,
streamlit, uvicorn + pytest/ruff/httpx dev extras). Note: the install
succeeds *because the declared dependencies are installable*; the code then
imports packages that were never declared (see G-005), so installation
success is not a signal of health.

### `pytest` — **0 tests run, 4 collection errors**

```
platform linux -- Python 3.12.16, pytest-9.2.0
collected 0 items / 4 errors

ERROR tests/integration/test_api.py
  tests/integration/test_api.py:3: in <module>
    from rag_engine.api.app import create_app
  src/rag_engine/__init__.py:1: -> from rag_engine.api.app import create_app
  src/rag_engine/api/app.py:7: -> from rag_engine.config import settings
  src/rag_engine/config.py:60: settings = Settings()
  pydantic_core.ValidationError: 1 validation error for Settings
    openai_api_key - Field required [type=missing]

ERROR tests/unit/test_document_loader.py
  from rag_engine.core.document_loader import chunk_texts  (ImportError behind config error)

ERROR tests/unit/test_rag_chain.py
  from rag_engine.models.schemas import RAGQueryResult  (ImportError behind config error)

ERROR tests/unit/test_vector_store.py
  from rag_engine.core.vector_store import QdrantVectorStore  (ImportError behind config error)

======================== 8 warnings, 4 errors in 0.42s =========================
```

Deprecation warnings also emitted: Pydantic v1-style `@validator` and
class-based `Config` in `config.py`.

**Interpretation:** the *first* failure is the import-time secret
requirement (G-004). Behind it, the remaining three tests cannot import
their symbols (G-006) and the routes cannot import `RAGChain` (G-001) and
the code imports undeclared langchain packages (G-005). With
`OPENAI_API_KEY` set the run still fails on the same collection errors —
verified separately during the fix workstream.

### `ruff check src tests` — **15 violations**

```
Found 15 errors. [*] 15 fixable with `--fix`.
```

(Import-order and unused-import class issues; full list reproducible via
`ruff check src tests` on commit 9f9ec0c.)

## 2. Root application import check

```bash
python -c "import custom_types"   # OK — imports cleanly
python -c "import main"           # OK — imports cleanly (all deps installed)
```

The root flat app is importable once its declared dependencies are
installed. This is consistent with the gap register: the root app's defects
are behavioral (lifecycle, security, unlabeled fallbacks), not
import-time. G-011 is therefore recorded as *partially verified*: the
implicit-Optional `source_id: str = None` is tolerated by the current
Pydantic (2.14) build rather than rejected, but remains invalid typing and
is flagged by type checkers; the `RAQQueryResult` typo and dead model are
confirmed.

## 3. Docker baseline

```bash
docker compose -f docker/docker-compose.yml up --build
```

Not executed in this environment (no Docker daemon available in the
sandbox). Static review instead: the Dockerfile installs the package
*before* copying `src/`, building an empty wheel (G-025), so the container
CMD cannot import `rag_engine.api.app`. To be re-validated in an
authorized Docker environment.

## 4. Deployed application

`https://grade-rag.streamlit.app/` — not modified in this mission. No
deployment authorization exists; changes remain in-repo only.

## 5. Summary

| Area | Baseline state |
|---|---|
| rag-engine tests | 0 pass / 4 collection errors |
| rag-engine lint | 15 violations |
| rag-engine import | `import rag_engine` fails (secret required at import; broken routes) |
| root app import | OK with deps installed |
| root app tests | none exist |
| root CI | none exists |
| rag-engine CI | never executed (mislocated workflow) |
| Docker | statically broken (install-before-copy) |
