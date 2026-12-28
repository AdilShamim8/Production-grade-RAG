"""Citations: numbered prompts, marker extraction, validation, extractive marking."""

from __future__ import annotations

from rag_engine.core.citations import (
    append_extractive_citations,
    build_citations,
    citation_prompt,
    extract_markers,
    validate_markers,
)


def test_citation_prompt_numbers_contexts():
    prompt = citation_prompt("q?", ["alpha evidence", "beta evidence"])
    assert "[1] alpha evidence" in prompt
    assert "[2] beta evidence" in prompt
    assert "bracketed numbers" in prompt


def test_extract_markers_ordered_unique():
    answer = "Budget is 42 [3][1] and rising [1] again [2]."
    assert extract_markers(answer) == [3, 1, 2]


def test_extract_markers_none_when_absent():
    assert extract_markers("plain answer without citations") == []


def test_validate_markers_range():
    assert validate_markers([1, 2, 5], n_contexts=3) == [True, True, False]


def test_build_citations_maps_provenance():
    contexts = ["budget is 42", "launch is March"]
    records = [
        {"source": "a.pdf", "page": 2, "text": "budget is 42"},
        {"source": "b.pdf", "page": 9, "text": "launch is March"},
    ]
    citations = build_citations("42 per [1] and March [2], also [7]", contexts, records)
    markers = [c.marker for c in citations]
    assert markers == [1, 2, 7]
    assert citations[0].source == "a.pdf"
    assert citations[0].page == 2
    assert citations[1].source == "b.pdf"
    assert citations[2].valid is False  # out-of-range hallucinated citation
    assert citations[2].snippet == ""


def test_append_extractive_citations_marks_snippets():
    contexts = ["budget is 42 million", "launch is March 3"]
    records = [
        {"source": "a.pdf", "page": 2, "text": "budget is 42 million"},
        {"source": "b.pdf", "page": 4, "text": "launch is March 3"},
    ]
    answer = (
        "I am using strict evidence-only mode. Relevant evidence:\n"
        "- budget is 42 million\n"
        "- launch is March 3"
    )
    marked, citations = append_extractive_citations(answer, contexts, records)
    assert "budget is 42 million [1]" in marked
    assert "launch is March 3 [2]" in marked
    assert [c.marker for c in citations] == [1, 2]
    assert citations[0].source == "a.pdf"


def test_append_extractive_citations_abstention_untouched():
    marked, citations = append_extractive_citations(
        "I don't know based on provided documents.",
        ["context"],
        [{"source": "s", "text": "context"}],
    )
    assert "I don't know" in marked
    assert citations == []
