"""Root API query quality: citations, hybrid strategy, abstention."""

from __future__ import annotations


def test_query_ai_returns_validated_citations(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    ).json()
    assert body["citations"], "extractive answers must carry citations"
    citation = body["citations"][0]
    assert citation["valid"] is True
    assert citation["source"] == sample_doc.name
    assert citation["marker"] >= 1
    assert f"[{citation['marker']}]" in body["answer"]


def test_query_reports_retrieval_method_and_budget(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    ).json()
    assert body["retrieval_method"] in {
        "dense+keyword",
        "hybrid_rrf",
        "raw-dense",
        "dense",
    }
    assert body["context_chars"] > 0


def test_hybrid_strategy_env_selection(client, sample_doc, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_STRATEGY", "hybrid")
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    ).json()
    assert body["retrieval_method"] == "hybrid_rrf"
    assert body["num_contexts"] >= 1


def test_abstention_when_evidence_irrelevant(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the weather on Mars?", "top_k": 3},
    ).json()
    # No keyword overlap with the handbook → canonical abstention.
    assert body["answer"].strip() == "I don't know based on provided documents."


def test_context_budget_trims_huge_top_k(client, sample_doc, monkeypatch):
    monkeypatch.setenv("CONTEXT_BUDGET_CHARS", "2000")
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 50},
    ).json()
    assert body["context_chars"] <= 2000 + 600  # whole-chunk slop allowance
