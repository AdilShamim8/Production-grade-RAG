# Architecture Overview

**Repository:** AdilShamim8/Production-grade-RAG (v0.2.0)

## One engine, two compositions

```text
                       ┌─────────────────────────── rag_engine (canonical engine) ───────────────────────┐
                       │ config (env-driven, v2 settings)                                          │
                       │ core/documents   lifecycle: hash-dedup, replace, delete, listing             │
                       │ core/document_loader  PDF/txt/md → provenance-carrying chunks                │
                       │ core/embeddings  multi-provider + retry + batching + hash fallback            │
                       │ core/vector_store  Qdrant wrapper: dim guard, filters, delete, scroll         │
                       │ core/retrieval   ranking, hybrid RRF, cache, budget, near-dup dedup           │
                       │ core/generation  provider routing with labeled modes                         │
                       │ core/citations   numbered markers + validation                               │
                       │ core/workflow_state  durable job registry + tombstones                       │
                       │ security/  uploads, confinement, rate limits                               │
                       │ observability/  redacted structured logs, metrics                            │
                       │ api/  packaged FastAPI (/api/v1)                                            │
                       └──────────────────────────────────────────────────────────────────────────────┘
                          ▲                                          ▲
        thin wrappers     │ data_loader / vector_db / custom_types    │ rag_engine.api.app
        (compat layer)    │                                          │
┌─────────────────────────┴──────────┐              ┌──────────────────┴──────────┐
│ ROOT APP                             │              │ PACKAGED API                │
│ main.py: /api/local-* endpoints     │              │ /api/v1/documents, /query   │
│ Inngest durable functions           │              │ own app factory + middleware │
│ streamlit_app.py: full product UI   │              │ ui/streamlit_app.py: thin UI │
└─────────────────────────────────────┘              └─────────────────────────────┘
```

## Request flow (query)

```text
Question
  → (cache hit? serve)
  → embed_query (provider, fallback→hash)
  → Qdrant search (source/owner filters pushed down, dim guard)
  → rank_records (keyword tokens + skill markers + vector score, near-dup dedup)
  → context budget (whole-chunk trim)
  → citation_prompt ([n]-numbered, untrusted-content framing)
  → generate_answer_with_mode → model | extractive | fallback(reason)
  → citations extracted + validated
  → response {answer, citations, mode, degraded_reason, latency_ms, …}
```

## Ingestion flow (durable)

```text
Event rag/ingest_pdf (deterministic id: uuid5(source+sha256))
  → resolve-and-validate (confinement, hash, tombstone, duplicate+completeness)
     permanent failure → inngest.NonRetriableError (job marked failed)
  → load-and-chunk (page provenance; nltk-missing → window fallback)
  → embed-and-upsert (retry transient; stable uuid5 point ids; owner stamp)
  → finalize (stale cleanup, job indexed)
Replays are duplicate-safe; deletes tombstone; restarts recover from the
job registry. Guarantee: at-least-once with idempotent effects.
```

## Key invariants (all test-enforced)

1. The index is derived state — uploads + re-ingestion rebuild it.
2. A degraded answer is always labeled; abstention over invention.
3. Every citation validates against retrieved evidence.
4. Writes invalidate the query cache.
5. Owner scoping happens in Qdrant filters, never in prompts alone.

## Decision records

- ADR-0002 canonical engine consolidation (`docs/decisions/`)
- ADR-0003 retrieval default: keyword rerank (benchmark-evidenced)
- ADR-0004 honesty contract for answer modes
- ADR-0005 durability: at-least-once with idempotent effects
