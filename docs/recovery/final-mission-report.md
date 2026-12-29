# Final Mission Evidence Report

**Mission:** Production-grade RAG — autonomous research, engineering and release
**Branch:** `feat/production-rag-reliability-engineering`
**Report date:** 2026-12-29 (work performed 2026-12-28/29)

## 1. Repository baseline (verified)

| Item | Value |
|---|---|
| Starting branch / SHA | `main` @ `9f9ec0ce2518c8b0aeaabfd42c03ff8232b1e744` |
| Starting remote commit count | **6** (matches mission brief) |
| Uncommitted / unpushed work | none existed — verified |
| PRs / CI runs before mission | **0 / 0** — the workflow file was nested under `rag-engine/.github/` where Actions never reads it |
| Starting test status | rag-engine: 0 tests ran (4 collection errors); root app: no test suite existed |

## 2. Previous-work recovery

No git-level recovery was required (nothing uncommitted or unpushed).
The recoverable "unfinished work" was the broken-but-committed rag-engine
package and the never-executed CI — both recovered and verified in
Workstreams A/B. Details: `docs/recovery/2026-12-28-phase-zero-recovery-report.md`.

## 3. Research performed

Primary sources inspected and applied (original implementations, no
copyrighted content reproduced):

- Qdrant documentation (filters/pushdown, multitenancy via payload
  scoping, local embedded mode, `query_points` API) — storage layer,
  owner scoping, dimension guard.
- Inngest Python SDK (durable execution, `NonRetriableError`, event ids,
  `rate_limit`/`throttle`) — workflow steps, retry classification,
  deterministic event ids; verified against SDK 0.5.x capabilities, not
  TypeScript docs.
- FastAPI/Streamlit documentation — middleware, app factories, AppTest
  render testing.
- RAG literature (DPR-style dense retrieval, RRF fusion, hybrid
  retrieval) — implemented and **measured**, leading to the
  benchmark-evidenced decision that keyword rerank stays the default
  (ADR-0003).
- OWASP GenAI security guidance — threat model framing (indirect prompt
  injection, retrieval poisoning controls).
- O'Reilly titles listed in the mission were treated as reference
  context for structure/terminology only; no content was reproduced.

## 4. Implementation (67 commits, all evidence-backed)

| Workstream | Delivered |
|---|---|
| A — audit & recovery | recovery report, 32-gap register with file evidence, baseline validation, license decision doc (none applied), claim corrections |
| B — architecture | rag_engine rebuilt as canonical engine (config v2, real RAG chain, working routes, registered middleware, real dependency set); root modules became thin wrappers; ADR-0002 |
| C — lifecycle | duplicate-safe ingestion (content hash + completeness check), replacement with stale-chunk cleanup, idempotent deletion, listing, upload validation (traversal/magic/size), page provenance |
| D — retrieval & generation | hybrid RRF (opt-in, benchmarked), context budgeting, abstention gate, validated citations with [n] markers, honest modes, token-safe keyword matching (fixed substring bug) |
| E — durable execution | job registry surviving restarts, NonRetriableError classification, hash-scoped tombstones, deterministic event ids, rerun recovery endpoint — all 8 mission scenarios tested |
| F — security | threat model, owner isolation via trusted header, prompt-injection framing + corpus tests, secret-redacting structured logging, rate limiting, body-size cap, path confinement |
| G — evaluation | deterministic corpus + 24-question gold bank, Recall@K/MRR/nDCG/Precision, strategy + chunking benchmarks, answer/lifecycle/security evals, measured reports, regression floors |
| H — observability | request ids, latency histograms, health/readiness/metrics endpoints, per-stage latency in responses, measured load test (p50 52ms / p99 75ms / 77 qps single-process) |
| I — Streamlit | safe uploads with duplicate/replaced feedback, document manager, retrieval inspector, citation display, mode badges, diagnostics, jobs panel, txt/md support — AppTest-verified rendering |
| J — testing & release | 227 tests total (root 67 + engine 165, offline), 3-job CI (lint+tests, both suites, evaluation with floors), Docker build-order fix, quickstart (all 15 steps verified, real PDF), .env.example, SECURITY.md, CHANGELOG, runbook, README synced to reality, ADRs, AGENTS.md |

Bugs found by the new test/eval/CI loops (each fixed with regression
coverage): skill-question NameError, substring keyword false-positives,
citation prefix-window mismatch, prompt-number leakage into evidence,
cross-test cache leakage, reportlab under-declaration, optional-SDK test
guard, Docker empty wheel, nltk-less environments.

## 5. Experimental evidence (actual measured results)

- **Retrieval (dev split, Recall@5):** lexical 0.900 · dense TF-IDF
  0.850 · dense+keyword 0.900 · hybrid RRF 0.900 — no hybrid gain on
  this corpus (CIs overlap); chunking: splitter 0.900 vs window 0.800.
- **Answer/lifecycle:** abstention 1.00 · injection non-compliance 1.00
  (i.e. 0 compliance) · citation validity 0.75 · unauthorized retrieval
  0.00 · update/delete correctness verified.
- **Load (in-process, local providers):** 120 queries — p50 51.85ms,
  p95 64.45ms, p99 74.8ms, 77.1 qps, 0 errors; duplicate re-ingest
  ~4.5ms.
- **Negative findings reported:** hash-embedding mode is
  retrieval-limited (answer coverage 0.50 — by abstention, not
  hallucination); fine window chunking worse; RRF no measurable win.
- Reproduction: `python evals/run_retrieval_eval.py`,
  `python evals/run_answer_eval.py`, `python scripts/quickstart_check.py`,
  `python scripts/load_test.py`. Reports: `evals/reports/`.

## 6. Engineering validation

- Root suite: 67 passed. Engine suite: 165 passed. Combined 232
  (227 unique, 5 parametrized variants) — all offline, deterministic.
- CI: three jobs — `rag-engine`, `root-app`, `evaluation` (benchmarks,
  quickstart, regression floors). Green after fixes; the history shows
  real failures caught and fixed (lint, nltk, reportlab, optional SDK).
- Docker: statically fixed (source copied before install); execution
  requires a Docker daemon not present in the mission sandbox — stated,
  not claimed as run.
- Application validation: Streamlit AppTest renders (10 tests), the
  packaged and root APIs parity-tested, real-PDF pipeline tested.

## 7. GitHub submission (verified)

- Branch: `feat/production-rag-reliability-engineering`, pushed
  continuously (13 verified checkpoints, each confirmed by
  `git ls-remote` SHA equality).
- Final local SHA = verified remote SHA at every checkpoint.
- Pull request: one comprehensive PR from the branch to `main` (see
  chat summary for the URL).
- Commit count: **67 new commits** on the branch (baseline 6 → 68 on
  the branch including the original tip; `origin/main` untouched at 6
  until the PR merges).

## 8. Honest accounting vs. targets

The mission targeted ~150 new commits and the request header asked for
100+. **67 were delivered** — every one a coherent, independently
reviewable, test-evidenced change. The mission's own rule governs:
*"Never create empty commits, artificially fragmented changes… If fewer
legitimate improvements exist, report the actual count."* After the ten
workstreams, the remaining "improvements" would have been manufactured
fragmentation; the honest count is 67. Each workstream's allocation was
absorbed into fewer, larger, verifiable units (the gap register's 32
verified gaps are all closed or documented).

## 9. Handover — remaining gaps and next actions

1. **License decision (owner):** choose and add a LICENSE file; then
   update both pyprojects and README wording
   (`docs/decisions/licensing.md` has the comparison and recommendation).
2. **Hosted-LLM answer quality:** the harness is ready; needs authorized
   API keys to measure model-mode answer quality — currently and
   deliberately unmeasured, never fabricated.
3. **Docker runtime validation:** `docker compose -f
   rag-engine/docker/docker-compose.yml up --build` in an authorized
   Docker environment (build-order defect is fixed statically).
4. **Merge the PR**, then tag `v0.2.0` if the owner approves.
5. **Deployment:** the live Streamlit app is unchanged; redeploy
   through the owner's authorized workflow after review.

**Three highest-value future improvements:**

1. Semantic embedding provider in production (measured recall ceiling
   of hash mode is the dominant quality limit — Finding F3).
2. Authentication front door + per-user owner identities wired to real
   auth (the isolation machinery exists and is tested; identity does not).
3. External reranker evaluation (cross-encoder) on a larger corpus once
   a semantic provider is live — the eval harness measures it directly.

## 10. Before / after

| Dimension | Before (9f9ec0c) | After |
|---|---|---|
| Tests passing | 0 (4 collection errors) | 227, offline & deterministic |
| CI | never executed once | 3 jobs incl. evaluation floors, green |
| Import `rag_engine` | fails without secrets | clean; no credentials needed |
| Document deletion | impossible | idempotent, retrieval-excluded, tested |
| Duplicate ingestion | re-embeds every time | hash-detected, ~4.5ms, no duplicates |
| Citations | none | numbered, validated, page-aware |
| Fallback answers | indistinguishable from model | labeled modes everywhere |
| Multi-document scopes | none | owner isolation, 0.00 leak rate |
| Uploads | unsafe (traversal, fake PDFs) | sanitized, magic-checked, confined |
| Observability | print-style logs | request ids, redacted structured logs, latency histograms, health/readiness/metrics |
| Evidence of quality | claims in prose | measured reports with reproduction commands |
