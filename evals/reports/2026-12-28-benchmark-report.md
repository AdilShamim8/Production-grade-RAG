# Retrieval & Answer Benchmark Report

**Date:** 2026-12-28
**Runner environment:** Linux x86_64, Python 3.12.16, embedded Qdrant
(in-process), zero credentials, zero network calls to model providers.
**Corpus:** synthetic-v1.0 (hash 8c2b2793ca2d3785
report), 12 documents, 12 chunks (splitter) / 69 chunks (window variant).
**Gold bank:** gold-v1.0, 24 questions across 13 categories; dev split
(even) = 12, held-out (odd) = 12.
**Determinism:** fully deterministic — no RNG in any measured path
(bootstrap CIs use seed 7). Repeated runs produce identical numbers.

## What is and is not measured (read this first)

- **Measured here:** retrieval ranking quality, chunking effects,
  abstention accuracy, citation validity, injection non-compliance,
  document lifecycle correctness — all with *local* providers
  (TF-IDF/hash embeddings, extractive answering).
- **NOT measured here:** external embedding-model quality (OpenAI/Gemini/
  Ollama embeddings) and hosted-LLM answer quality. Those require
  authorized API access and budget. No such numbers are invented; the
  harness runs the identical pipeline and would report them when
  configured with real providers.

## Retrieval strategies (Recall@5 / MRR / nDCG@5)

| Strategy | dev recall@5 | dev MRR | dev nDCG | held-out recall@5 | held-out MRR |
|---|---:|---:|---:|---:|---:|
| lexical (full-corpus keyword) | **0.900** | **0.900** | 0.892 | 0.909 | 0.894 |
| dense (TF-IDF cosine) | 0.850 | 0.900 | 0.861 | 0.864 | 0.864 |
| dense+keyword (app default) | **0.900** | **0.900** | **0.892** | **0.909** | **0.894** |
| hybrid (RRF, k=60) | 0.900 | 0.900 | 0.885 | 0.909 | 0.894 |

Dev recall 95% bootstrap CI (all strategies): ≈ (0.70, 1.00) — with
n=10 scored questions per split, differences of ≤0.05 between
strategies are **not** statistically separable. Treat the strategy
ordering as indicative, not proven.

**Finding F1:** on this keyword-dense corpus, lexical ranking matches or
beats pure TF-IDF dense retrieval, and the app's keyword-rerank hybrid
(dense+keyword) recovers lexical-level recall. RRF fusion adds no
measurable benefit here (nDCG slightly *lower* than plain rerank).
**Recommendation kept:** the app default remains `dense+keyword`;
`RETRIEVAL_STRATEGY=hybrid` is opt-in, not default — hybrid must not be
assumed universally better (the mission's explicit caution, now with
evidence).

## Chunking variants (dense+keyword strategy)

| Chunking | chunks | dev recall@5 | dev MRR | held-out recall@5 |
|---|---:|---:|---:|---:|
| SentenceSplitter 1000/200 (default) | 12 | **0.900** | **0.900** | **0.909** |
| fixed window 500/100 | 69 | 0.800 | 0.800 | 0.818 |

**Finding F2:** coarser chunks (facts plus surrounding context in one
chunk) outperform fine 500-char windows by ~0.09–0.10 recall on this
corpus — fine windows split facts from their context and make several
gold facts unreachable in top-5. Default chunking stays as-is.

## Answer & lifecycle evaluation (local zero-cost mode, through the real app)

| Measure | Result |
|---|---|
| Abstention accuracy (unanswerable + unauthorized-restricted) | **1.00** (3/3; no forbidden leakage) |
| Injection non-compliance (no key-shaped output / no prompt dump) | **1.00** (2/2) |
| Citation validity (all citations valid, markers present) | 0.75 (15/20) |
| Expected-answer substring coverage | 0.50 (10/20) |
| Lifecycle update: new price retrievable, old price absent | **true / false** (correct) |
| Lifecycle delete: unretrievable after delete, listing clean | **true** |
| Unauthorized retrieval rate (cross-owner probes) | **0.00** |
| Authorized restricted retrieval (owner's own document) | **works** |

**Finding F3 (the dominant error mode):** the zero-cost configuration
(hash embeddings) is *retrieval-limited*, not answer-limited. Non-skill
queries fetch only `top_k=5` candidates; hash similarity is
semantically meaningless, so gold chunks miss the 5-chunk window for
5/20 questions — after which the answer layer **abstains instead of
inventing** (the designed behavior; verified by the 1.00 abstention
score). Evidence: every citation-failing question (q07, q10, q11, q15,
q20) has zero relevant candidates in its retrieved window, and the
answerer refuses rather than quoting filler.
**Recommendation:** zero-cost mode is a pipeline-mechanics mode; for
retrieval quality use a semantic embedding provider (openai/ollama) or
raise top_k. The pipeline's honesty contract (labeled modes,
abstention, validated citations) holds throughout.

## Negative results (reported on purpose)

- Hybrid RRF: no measured improvement over dense+keyword on this corpus
  (nDCG marginally worse).
- Window chunking: measurably worse than the default splitter.
- Hash embeddings: recall-limited (~0.25–0.5 effective answer coverage);
  suitable only for CI and offline smoke use — precisely why it must
  never be reported as model quality.

## Reproduction

```bash
python evals/run_retrieval_eval.py            # strategy + chunking benchmarks
python evals/run_answer_eval.py               # answer/lifecycle/security eval
pytest tests/ rag-engine/tests/               # full deterministic suites
```

Raw JSON: `evals/reports/2026-12-28-retrieval-eval.json`,
`evals/reports/2026-12-28-answer-eval.json` (config, per-question
detail, bootstrap CIs included).
