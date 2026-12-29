# Operations Runbook — Production-grade RAG

## Service topology

| Service | Port | Purpose |
|---|---|---|
| Streamlit UI | 8501 | operator interface (`streamlit run streamlit_app.py`) |
| FastAPI app (`main:app`) | 8000 | local API + Inngest functions endpoint |
| Inngest Dev Server | 8288 | durable workflow executor (dev) |
| Qdrant | 6333 (optional) | remote vector storage; **embedded fallback** at `QDRANT_PATH` when absent |

## Startup (local, no cost)

```bash
# Terminal A — API
python -m uvicorn main:app --host 127.0.0.1 --port 8000
# Terminal B — UI
python -m streamlit run streamlit_app.py
# Optional Terminal C — durable workflows
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

Everything works without Terminal C (local mode) and without any Qdrant
server or model credentials: embedded Qdrant + hash embeddings +
extractive answering (honestly labeled as extractive, never as model
answers). For semantic retrieval quality, set a real embedding provider
in `.env` (see `.env.example`).

## Health & diagnostics

- `GET /api/health` — status, storage mode (embedded/remote), provider
  configuration, point count, uptime.
- `GET /api/readiness` — can queries be served right now.
- `GET /api/metrics` — latency histograms and call counters
  (process-lifetime).
- `GET /api/ingestions` — durable ingestion jobs; `?stale_only=true`
  lists jobs stuck in `processing` (crash recovery candidates).
- UI: the "🩺 System diagnostics" expander surfaces the same information.

## Common incidents

### Queries return "I don't know" for everything
1. `GET /api/documents` — is anything indexed? If empty, ingest first.
2. If zero-cost mode (hash embeddings) is active, retrieval is
   lexically limited by design — switch `EMBED_PROVIDER` to a real
   provider or raise `top_k`. This is the measured limitation in
   `evals/reports/*-benchmark-report.md` (Finding F3).
3. Confirm the collection dimension matches the provider: a
   `DimensionMismatchError` (409) means `EMBED_PROVIDER`/`EMBED_DIM`
   changed against an existing collection. Use a new
   `QDRANT_COLLECTION` or delete the old one.

### Answers are labeled "fallback"
The configured LLM provider failed; the response carries
`degraded_reason` with the exact error. Fix the provider (key, base URL,
model name). The answer shown is extractive evidence — by design it is
labeled, never passed off as model output.

### Ingestion rejected with 400 "escapes the allowed ingest directories"
Paths outside the uploads directory are refused by default. Allowlist
additional trusted roots via `RAG_ALLOWED_INGEST_DIRS` (comma-separated
absolute paths) — a deliberately explicit trust decision.

### Stale `processing` jobs after a crash
`GET /api/ingestions?stale_only=true` lists them. Recovery = re-send the
ingest event or re-POST `/api/local-ingest`: ingestion is idempotent
(stable point ids, duplicate detection, stale cleanup) so a re-run
heals partial indexes instead of duplicating data. Guarantee level:
at-least-once with idempotent effects (not exactly-once).

### 429 responses
The per-IP rate limiter (`RAG_RATE_LIMIT_RPM`, default 120/min) is
active. Scale it for trusted internal use, or front the app with a real
limiter for public exposure.

## Backup / restore

- **Index**: remote Qdrant — standard Qdrant snapshot tooling; embedded
  mode — copy the `QDRANT_PATH` directory while the process is stopped.
- **Uploads**: copy the `uploads/` directory.
- **Job registry**: `RAG_STATUS_FILE` (default
  `ingestion_status.json`) — plain JSON, copy alongside.
- **Rebuild-from-source**: uploads + re-ingestion fully reconstructs the
  index (content hashing makes re-ingestion duplicate-safe); the index
  is derived state, not the source of truth for documents.

## Deployment cautions

- Bind to localhost unless an authenticating reverse proxy fronts the
  API. No authentication exists in-app (threat model S-12).
- `RAG_TRUSTED_OWNER_HEADER` only makes sense when a trusted proxy sets
  that header; it must never be client-settable.
- The packaged rag-engine API is a trusted-network service.
