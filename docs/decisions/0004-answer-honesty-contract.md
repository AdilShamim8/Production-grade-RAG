# ADR-0004: The answer honesty contract

**Status:** accepted (2026-12-28)

## Context

The original application silently returned extractive snippets when
providers failed, and quoted the first chunk even for questions with
zero relevant evidence — a client could not distinguish a model answer
from a degraded fallback, and irrelevant evidence posed as an answer.

## Decision

Every answer-producing surface carries an explicit mode:

- `model` — a provider generated the answer;
- `extractive` — deterministic evidence quoting (local mode);
- `fallback` — the requested provider failed and extraction served the
  answer, with the failure reason attached.

Rules, test-enforced:

1. Modes are surfaced in the root API, packaged API, Inngest workflow
   outputs, and the Streamlit UI badges.
2. Zero-relevance retrieval yields the canonical abstention
   ("I don't know based on provided documents.") — never a random chunk.
3. Local/zero-cost configuration is labeled extractive everywhere and
   is never reported as model quality in documentation or benchmarks.
4. Extractive answers attach validated citations; invalid markers are
   flagged rather than silently accepted.

## Consequences

- Slightly more response surface (mode, degraded_reason) — cheap
  insurance against silent degradation, the exact failure mode the
  original app had.
- Downstream consumers can route on mode (alert on `fallback` rate).
- The abstention path is measured (1.00 accuracy on unanswerable and
  unauthorized questions) rather than assumed.
