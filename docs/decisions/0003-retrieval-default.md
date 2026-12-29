# ADR-0003: Retrieval default stays keyword-rerank; hybrid is opt-in

**Status:** accepted (2026-12-28, benchmark-evidenced)

## Context

Workstream D added hybrid dense+lexical RRF retrieval. The mission
explicitly required not assuming hybrid or reranking improves
performance — measure first.

## Evidence

`evals/reports/2026-12-28-benchmark-report.md`, measured on the
synthetic corpus (dev split, Recall@5):

| strategy | recall@5 | nDCG@5 |
|---|---:|---:|
| lexical | 0.900 | 0.892 |
| dense (TF-IDF) | 0.850 | 0.861 |
| dense+keyword (default) | 0.900 | 0.892 |
| hybrid RRF | 0.900 | 0.885 |

RRF fusion matched the default's recall and slightly *lowered* nDCG;
with n=10 per split the 95% bootstrap CIs overlap — no statistically
separable win for hybrid on this corpus.

## Decision

`RETRIEVAL_STRATEGY=keyword` (dense+keyword rerank) remains the default.
Hybrid ships as opt-in configuration, available for corpora where it
earns its complexity. The evaluation harness exists precisely so this
choice is revisitable with data.

## Consequences

- No unearned complexity in the default path.
- Hybrid proponents must bring benchmark numbers, not assumptions.
- Re-run `python evals/run_retrieval_eval.py` when the corpus or
  embedding provider changes.
