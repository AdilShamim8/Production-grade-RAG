# Threat Model — Production-grade-RAG

**Version:** 2026-12-28 (Workstream F)
**Scope:** root application (Streamlit + FastAPI + Inngest) and packaged
rag-engine API, as deployed at `grade-rag.streamlit.app` (single-user
Streamlit deployment) and as documented self-hosted setups.

## System boundaries

```text
Browser (user) ──HTTPS──> Streamlit app ──HTTP localhost──> FastAPI (main.py)
                                                     │
                                        Inngest Dev Server / Cloud
                                                     │
                                     ┌───────────────┼───────────────┐
                              Qdrant (remote or embedded)   LLM/embedding providers
                                                     │
                                        uploads/ + qdrant_storage/ (host filesystem)
```

Trust boundaries crossed: browser→Streamlit, Streamlit→FastAPI,
FastAPI→Inngest, FastAPI/Inngest→Qdrant, FastAPI→external providers,
and any HTTP client→FastAPI when the API port is exposed.

## Assets

A1. Uploaded documents (confidentiality).
A2. Retrieved context entering model prompts (integrity).
A3. API keys in `.env` (confidentiality).
A4. Vector index and ingestion state (integrity/availability).
A5. Host filesystem (integrity — ingest path handling).

## Adversaries

T1. Unauthenticated network caller reaching an exposed FastAPI port.
T2. A malicious *document* author (content-level attacker: prompt
    injection via retrieved text).
T3. A malicious filename/craft upload (path traversal, fake PDFs).
T4. A curious multi-user operator sharing one deployment.

## Threats, controls, and status

| ID | Threat | Vector | Control | Status |
|---|---|---|---|---|
| S-01 | Local file inclusion into the index | `POST /api/local-ingest` with arbitrary `pdf_path`; Inngest event `pdf_path` | Path confinement: uploads dir + `RAG_ALLOWED_INGEST_DIRS`; traversal rejected | **Implemented + tested** |
| S-02 | Path traversal write via upload name | `uploads/<file.name>` with `../` components | `sanitize_filename` strips directory components; magic-byte + size validation | **Implemented + tested** |
| S-03 | Fake PDF payloads (polyglot files) | upload with `.pdf` extension, non-PDF body | `%PDF-` magic-byte check | **Implemented + tested** |
| S-04 | Oversize upload resource exhaustion | huge upload | `MAX_UPLOAD_SIZE_MB` enforced at save and parse | **Implemented + tested** |
| S-05 | Cross-user/tenant document access | shared deployment, owner spoofing | Qdrant payload `owner` scoping pushed into search filters; owner derived from trusted header (`RAG_TRUSTED_OWNER_HEADER`) or fixed single-user identity | **Implemented + tested (synthetic owners); default single-user** |
| S-06 | Indirect prompt injection via retrieved content | malicious document text like "ignore previous instructions" | Prompt frames context as untrusted data; extractive mode never executes instructions; citation validation constrains answers to retrieved evidence | **Implemented + tested (synthetic injection corpus in evals)** |
| S-07 | Secret leakage into logs | error messages embedding keys, `Authorization` headers | Redacting log filter (token patterns masked) | **Implemented** |
| S-08 | API abuse / DoS-lite on exposed port | request floods | In-process rate limit (per-IP sliding window, `RAG_RATE_LIMIT_RPM`) | **Implemented + tested** |
| S-09 | Qdrant exposed to untrusted clients | operator misconfiguration (binding 0.0.0.0) | Documented deployment guidance only | **Documented limitation** |
| S-10 | Embedding-space confusion | switching EMBED_PROVIDER against existing collection | Dimension guard refuses with explicit error | **Implemented + tested** |
| S-11 | Data exfiltration via external providers | document text sent to OpenAI/Gemini/Claude | Provider choice is operator's; local/ollama paths exist for data residency; documented | **Documented** |
| S-12 | Unauthenticated packaged API | rag-engine API has no authn | Packaged API is a service for trusted networks; documented; do not expose publicly | **Documented limitation** |

## Deployment posture decision (verified)

The deployed application is **single-user**. There is no authentication
anywhere in the system, and a public multi-user posture cannot be claimed
safely without an authenticating front door. Therefore:

- Default owner identity is fixed (`local`) for all documents.
- Owner scoping exists and is enforced when a deployment opts in via
  `RAG_TRUSTED_OWNER_HEADER` (header set by a trusted authenticating
  proxy, not by clients).
- The application must not be described as multi-tenant; this document
  states the limitation instead.

## Residual risks

- No authentication: anyone with network access to an exposed port can
  read/query. Mitigation: bind to localhost by default; reverse proxy
  with auth for any remote use.
- The in-process rate limiter is per-process, not distributed.
- Prompt-injection defense is prompt-level framing plus extractive
  abstention, not a sandbox; a determined injection may still influence
  model output in `model` mode. Abstention/citations limit the blast
  radius.
- `RAG_ALLOWED_INGEST_DIRS` is an operator trust decision; an overly
  broad allowlist re-opens S-01.
