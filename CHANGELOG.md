# Changelog

All notable changes to this repository. Dates are in ISO format.

## [0.2.0] — 2026-12-28 — Reliability engineering mission

### Recovered / repaired (previously broken on main)

- The packaged `rag-engine` was import-broken (routes importing classes
  that never existed, a duplicated module standing in for the RAG chain,
  missing dependencies, zero passing tests). Rebuilt as the canonical
  engine; the packaged API now serves and its suite passes (146 tests).
- CI never executed once (workflow hidden in `rag-engine/.github/`);
  relocated to the repository root, now running lint + both test suites
  on every push.
- The packaged UI called API paths that did not exist; fixed.
- The Docker image installed the package before copying its source,
  producing an empty wheel; build order corrected.

### Added

- Document lifecycle: duplicate-safe ingestion (content-hash detection),
  replacement with stale-chunk cleanup, idempotent deletion, listing —
  all verified against the real embedded Qdrant.
- Durable execution: ingestion job registry surviving restarts,
  permanent/transient error classification with
  `inngest.NonRetriableError`, hash-scoped delete tombstones, duplicate
  event suppression via deterministic event ids; all eight mission
  scenarios tested.
- Retrieval: hybrid dense+lexical RRF (opt-in), context budgeting,
  source-hint pushdown into Qdrant filters (was a post-filter that
  could lose the hinted document entirely).
- Citations: numbered evidence markers, validation against retrieved
  evidence, extractive citation attachment with source/page provenance.
- Honesty contract: answer modes (model/extractive/fallback) with
  degraded reasons surfaced in every API and UI surface; canonical
  abstention when evidence is irrelevant (was: quote-first-chunk).
- Security: upload validation and path confinement, owner isolation
  with trusted-header identity, prompt-injection framing, secret-redacting
  structured logging, per-IP rate limiting, threat model.
- Observability: request IDs, latency histograms, health/readiness/
  metrics endpoints, per-stage latency in query responses.
- Evaluation suite: deterministic synthetic corpus + 24-question gold
  bank, Recall@K/Precision@K/MRR/nDCG, retrieval strategy and chunking
  benchmarks, answer/lifecycle/security evals, committed measured
  reports. Two production bugs were found by this suite (substring
  keyword matching; citation window mismatch).
- Root application test suite (58 tests) — previously zero.

### Changed

- Root app modules are thin compatibility wrappers over the engine
  (single implementation of provider, retrieval and lifecycle logic).
- Keyword matching is token-safe (substring matches like "out" in
  "without" caused filler text to outscore evidence).
- `qdrant-client` compatibility pinned against the `query_points` API.

### Not done / out of scope (unchanged)

- License selection: awaiting owner decision (see
  `docs/decisions/licensing.md`); nothing here may be called
  open-licensed yet.
- Hosted-LLM answer-quality measurements: require authorized API
  access; the harness is ready and the reports say so explicitly.
