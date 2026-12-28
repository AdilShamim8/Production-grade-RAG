# Security Policy

## Posture (verified 2026-12-28)

This application is **single-user by default**: there is no
authentication layer, and the public Streamlit deployment runs one
operator's session. Multi-user document isolation exists and is tested
(see below), but the application must not be described as multi-tenant
until an authenticated front door is added.

- Full threat model with control status: `docs/security/threat-model.md`
- Gap register with security items: `docs/audit/gap-register.md`

## Implemented and tested controls

| Control | Where | Tests |
|---|---|---|
| Ingest path confinement (uploads dir + `RAG_ALLOWED_INGEST_DIRS`) | `rag_engine/security/uploads.py` | `tests/test_security.py`, `rag-engine/tests/unit/test_uploads.py` |
| Upload filename sanitization (path traversal) | `rag_engine/security/uploads.py` | same |
| PDF magic-byte verification | `rag_engine/security/uploads.py` | same |
| Upload size limits | `rag_engine/security/uploads.py` | same |
| Owner-scoped retrieval/deletion (Qdrant payload filters) | storage layer pushdown | `tests/test_security.py` |
| Cross-owner isolation (0.00 unauthorized retrieval rate measured) | answer eval | `evals/run_answer_eval.py` |
| Indirect prompt-injection framing + abstention | `rag_engine/core/citations.py`, generation | injection corpus evals |
| Credential redaction in logs (incl. split-template leakage) | `rag_engine/observability/logging.py` | `test_observability.py` |
| In-process per-IP rate limiting (429 + Retry-After) | `rag_engine/security/rate_limit.py` | `test_security.py` |
| Embedding-space dimension guard | `rag_engine/core/vector_store.py` | `test_vector_store.py` |

## Known limitations (do not paper over these)

- No authentication: never expose the FastAPI port beyond localhost
  without a reverse proxy that authenticates users.
- The packaged rag-engine API has no authn; treat it as a service for
  trusted networks only.
- The rate limiter is per-process.
- Prompt-injection defense is framing + abstention, not a sandbox.

## Reporting

Use the repository's GitHub issues for security-relevant findings. Do
not open detailed exploit write-ups publicly before a fix exists.
