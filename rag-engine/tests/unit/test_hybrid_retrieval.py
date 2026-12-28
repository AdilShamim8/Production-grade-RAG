"""Hybrid retrieval: RRF fusion, budgeting, strategy dispatch."""

from __future__ import annotations

import pytest

from rag_engine.core.retrieval import (
    apply_context_budget,
    hybrid_search_contexts,
    lexical_overlap,
    rrf_fuse,
)


def test_lexical_overlap_counts():
    assert lexical_overlap("quarterly budget report", ["quarterly", "budget"]) == 2
    assert lexical_overlap("unrelated", ["quarterly"]) == 0


def test_rrf_fuse_rewards_agreement():
    fused = rrf_fuse(
        {
            "dense": ["a", "b", "c"],
            "lexical": ["b", "a", "d"],
        }
    )
    # 'a' and 'b' appear high in both rankings; 'c'/'d' appear in one each.
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]
    assert fused["a"] == pytest.approx(fused["b"])


def test_rrf_fuse_single_signal():
    fused = rrf_fuse({"dense": ["x", "y"]})
    assert fused["x"] > fused["y"]


def test_hybrid_search_orders_by_fused_score(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    from tests.unit.test_retrieval import FakeStorage

    # Dense ranking puts filler first (higher vector score); lexical
    # ranking puts budget first. Fusion must resolve toward budget.
    fake = FakeStorage(
        [
            {"text": "random filler about cooking", "source": "f.pdf", "score": 0.95},
            {
                "text": "The quarterly budget is 42 million dollars",
                "source": "b.pdf",
                "score": 0.30,
            },
            {
                "text": "budget related planning notes",
                "source": "n.pdf",
                "score": 0.10,
            },
        ]
    )
    result = hybrid_search_contexts(
        "what is the quarterly budget?", 3, storage=fake, candidate_multiplier=1
    )
    assert result["method"] == "hybrid_rrf"
    assert result["contexts"][0] == "The quarterly budget is 42 million dollars"
    assert "budget related planning notes" in result["contexts"]
    assert result["sources"][0] == "b.pdf"


def test_hybrid_search_empty_results(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    from tests.unit.test_retrieval import FakeStorage

    result = hybrid_search_contexts("q", 5, storage=FakeStorage([]))
    assert result == {
        "contexts": [],
        "sources": [],
        "records": [],
        "method": "hybrid_rrf",
    }


def test_apply_context_budget_trims_whole_chunks():
    contexts = ["a" * 100, "b" * 100, "c" * 100]
    records = [{"text": c} for c in contexts]
    kept, kept_records, total = apply_context_budget(
        contexts, records, budget_chars=250
    )
    assert kept == contexts[:2]  # whole chunks only
    assert total == 200
    assert len(kept_records) == 2


def test_apply_context_budget_keeps_at_least_one():
    contexts = ["x" * 5000]
    records = [{"text": contexts[0]}]
    kept, _records, total = apply_context_budget(contexts, records, budget_chars=10)
    assert kept == contexts  # never zero when evidence exists
    assert total == 5000


def test_context_budget_env(monkeypatch):
    monkeypatch.setenv("CONTEXT_BUDGET_CHARS", "1500")
    from rag_engine.config import get_settings

    assert get_settings().context_budget_chars == 1500


def test_retrieval_strategy_validation(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_STRATEGY", "nonsense")
    from rag_engine.config import Settings

    with pytest.raises(ValueError):
        Settings(_env_file=None)
