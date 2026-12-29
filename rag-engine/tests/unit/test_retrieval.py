"""Retrieval: keyword extraction, ranking, scoped search."""

from __future__ import annotations

from rag_engine.core.retrieval import (
    compact_spaced_letters,
    extract_keywords,
    is_skill_question,
    normalize_for_match,
    rank_records,
    search_contexts,
)


def test_extract_keywords_filters_stopwords_and_short_tokens():
    kws = extract_keywords("Tell me about the PDF and API keys?")
    assert "pdf" not in kws  # stopword for this domain
    assert "tell" not in kws and "me" not in kws and "about" not in kws
    assert "api" in kws and "keys" in kws


def test_extract_keywords_preserves_order_and_dedupes():
    assert extract_keywords("data data pipeline pipeline core") == [
        "data",
        "pipeline",
        "core",
    ]


def test_normalize_for_match():
    assert normalize_for_match("Hello, World!") == "hello world"


def test_compact_spaced_letters():
    assert compact_spaced_letters("P y t h o n developer") == "Python developer"


def test_is_skill_question():
    assert is_skill_question("what skills does she have?")
    assert is_skill_question("describe the tech stack")
    assert not is_skill_question("what is the budget?")


def test_rank_records_prefers_keyword_overlap():
    question = "what is the quarterly budget?"
    records = [
        {"text": "random unrelated cooking text", "source": "a.pdf", "score": 0.9},
        {"text": "The quarterly budget is 42 million dollars", "source": "b.pdf", "score": 0.4},
    ]
    contexts, sources = rank_records(question, records, top_k=2)
    assert contexts[0].startswith("The quarterly budget")
    assert sources == ["b.pdf", "a.pdf"]


def test_rank_records_dedupes_identical_text():
    records = [
        {"text": "identical chunk", "source": "a.pdf", "score": 0.5},
        {"text": "identical chunk", "source": "b.pdf", "score": 0.4},
    ]
    contexts, _ = rank_records("anything", records, top_k=5)
    assert contexts == ["identical chunk"]


def test_rank_records_empty():
    assert rank_records("q", [], 5) == ([], [])


class FakeStorage:
    """Records search() arguments and applies source/owner pushdown like Qdrant."""

    def __init__(self, records):
        self.records = records
        self.calls = []

    def search(self, query_vector, top_k, source=None, owner=None):
        self.calls.append({"top_k": top_k, "source": source, "owner": owner})
        selected = [
            r
            for r in self.records
            if (source is None or r["source"] == source)
            and (owner is None or r.get("owner") == owner)
        ]
        out = [
            {
                "text": r["text"],
                "source": r["source"],
                "score": r.get("score", 0.5),
                "page": r.get("page"),
                "chunk_index": r.get("chunk_index"),
            }
            for r in selected
        ]
        return {
            "contexts": [r["text"] for r in out],
            "sources": sorted({r["source"] for r in out}),
            "records": out,
        }


def test_search_contexts_passes_source_hint_to_storage(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    fake = FakeStorage(
        [
            {
                "text": "The quarterly budget is 42 million dollars",
                "source": "report.pdf",
                "score": 0.9,
            },
            {"text": "irrelevant filler text", "source": "other.pdf", "score": 0.2},
        ]
    )
    result = search_contexts(
        "what is the quarterly budget?", 5, source_hint="report.pdf", storage=fake
    )
    # Source hint reached the storage layer (pushdown, not post-filter).
    assert fake.calls[0]["source"] == "report.pdf"
    assert result["contexts"]
    assert result["sources"] == ["report.pdf"]
    assert result["records"]


def test_search_contexts_case_insensitive_hint_fallback(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    fake = FakeStorage(
        [{"text": "budget facts here", "source": "Report.PDF", "score": 0.9}]
    )
    result = search_contexts("budget?", 5, source_hint="report.pdf", storage=fake)
    # Exact-match pushdown returned nothing → unfiltered retry → post-filter.
    assert fake.calls[0]["source"] == "report.pdf"
    assert fake.calls[1]["source"] is None
    assert result["contexts"] == ["budget facts here"]


def test_rank_records_skill_question_regression():
    """Skill questions must not crash the ranker (CI lint caught a
    NameError left behind by the keyword_overlap refactor)."""
    records = [
        {
            "text": "Skills include Python and retrieval engineering",
            "source": "s.pdf",
            "score": 0.5,
        },
        {"text": "unrelated filler", "source": "f.pdf", "score": 0.4},
    ]
    contexts, _sources = rank_records("what skills are listed?", records, top_k=2)
    # The skill-marked record must rank first (and not raise NameError).
    assert contexts[0] == "Skills include Python and retrieval engineering"


# --- query cache ---------------------------------------------------------


class CachingStorage:
    """Fake with cache-compatible attributes, counting search calls."""

    mode = "embedded"
    collection = "docs"

    def __init__(self, records):
        self.records = records
        self.searches = 0

    def search(self, query_vector, top_k, source=None, owner=None):
        self.searches += 1
        return {
            "contexts": [r["text"] for r in self.records],
            "sources": [r["source"] for r in self.records],
            "records": self.records,
        }


def test_query_cache_hits_and_invalidation(monkeypatch):
    from rag_engine.core.retrieval import (
        invalidate_query_cache,
        query_cache_stats,
    )

    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("RAG_QUERY_CACHE_TTL_S", "60")
    fake = CachingStorage(
        [{"text": "budget is 42 million", "source": "a.pdf", "score": 0.9}]
    )

    first = search_contexts("what is the budget?", 5, storage=fake)
    second = search_contexts("what is the budget?", 5, storage=fake)
    assert first == second
    assert fake.searches == 1  # second query was a cache hit
    assert query_cache_stats()["hits"] >= 1

    # A write invalidates: the next query recomputes.
    invalidate_query_cache()
    search_contexts("what is the budget?", 5, storage=fake)
    assert fake.searches == 2


def test_query_cache_ttl_expiry(monkeypatch):

    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("RAG_QUERY_CACHE_TTL_S", "0")  # expire instantly
    fake = CachingStorage(
        [{"text": "budget is 42 million", "source": "a.pdf", "score": 0.9}]
    )
    search_contexts("what is the budget?", 5, storage=fake)
    search_contexts("what is the budget?", 5, storage=fake)
    assert fake.searches == 2  # TTL=0 -> never cached


def test_query_cache_bounded(monkeypatch):
    from rag_engine.core.retrieval import QueryCache

    monkeypatch.setenv("RAG_QUERY_CACHE_TTL_S", "60")
    cache = QueryCache(max_entries=3)
    for i in range(5):
        cache.put((i,), {"v": i})
    assert len(cache._entries) == 3
    assert cache.get((0,)) is None  # oldest evicted
    assert cache.get((4,)) == {"v": 4}


def test_rank_records_suppresses_near_duplicates():
    base = "The quarterly budget is 42 million dollars for the fiscal year"
    records = [
        {"text": base, "source": "a.pdf", "score": 0.9},
        {"text": base + " again", "source": "a.pdf", "score": 0.8},
        {"text": "Completely different launch timeline content", "source": "b.pdf", "score": 0.5},
    ]
    contexts, _sources = rank_records("what is the quarterly budget?", records, top_k=5)
    # The near-duplicate fragment is dropped; distinct evidence survives.
    assert len(contexts) == 2
    assert any("launch timeline" in c for c in contexts)
    assert sum(1 for c in contexts if "42 million" in c) == 1
