# Evaluation Suite

Reproducible, offline, credential-free evaluation of the RAG pipeline.

- `corpus.py` — deterministic synthetic corpus (12 documents, unique
  `FACT-*` markers, distractor content so retrieval must rank, not
  saturate). Versioned; `corpus_hash()` pins the exact content.
- `gold.py` — 24-question gold bank across 13 categories (direct,
  numerical, identifier, multi-doc, comparative, procedural, paraphrase,
  unanswerable, conflict, updated, restricted, injection) with a
  deterministic dev/held-out split.
- `metrics.py` — Recall@K, Precision@K, MRR, nDCG, bootstrap CIs.
- `embedders.py` — hash (pipeline-only control) and fitted TF-IDF
  (measurable lexical-statistical similarity) embedders.
- `run_retrieval_eval.py` — strategy and chunking benchmarks.
- `run_answer_eval.py` — abstention, citation validity, injection
  compliance, update/delete lifecycle and cross-owner isolation, driven
  through the real FastAPI app.
- `reports/` — committed JSON results and the benchmark report. Reports
  are the record of *actual measured runs*; regenerate with the
  commands in the report.

## Rules

1. Nothing is fabricated: every number in `reports/` came from an
   execution on this machine, reproducible by the commands above.
2. Deterministic local runs are labeled as pipeline measurements, never
   as LLM/model quality.
3. Model-mode answer quality is out of scope offline; the harness will
   measure it only with authorized provider credentials, and the report
   will say when that has not happened.
