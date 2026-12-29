"""Generation: provider routing, transparent degradation, abstention."""

from __future__ import annotations

from rag_engine.core.generation import (
    MODE_EXTRACTIVE,
    MODE_FALLBACK,
    MODE_MODEL,
    GenerationResult,
    context_prompt,
    evidence_only_answer,
    generate_answer,
    generate_answer_with_mode,
    is_abstention,
    local_answer,
)


def test_local_mode_is_labeled_extractive():
    prompt = context_prompt("what color is the sky?", ["the sky is blue"])
    result = generate_answer_with_mode(prompt)
    assert result.mode == MODE_EXTRACTIVE
    assert "blue" in result.answer


def test_abstention_when_no_evidence_matches():
    """G-018: zero keyword overlap must abstain, not quote a random chunk."""
    prompt = context_prompt("what color?", ["the quarterly budget is 42 million"])
    result = generate_answer_with_mode(prompt)
    assert is_abstention(result.answer)


def test_legacy_string_contract():
    prompt = context_prompt("what color?", ["the sky is blue"])
    assert isinstance(generate_answer(prompt), str)


def test_ollama_failure_degrades_labeled(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://unreachable.invalid")

    def failing_post(url, **kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(
        "rag_engine.core.generation.requests.post", failing_post
    )
    prompt = context_prompt("what color is the sky?", ["the sky is blue"])
    result = generate_answer_with_mode(prompt)
    assert result.mode == MODE_FALLBACK
    assert result.degraded_reason and "ollama" in result.degraded_reason.lower()
    assert "blue" in result.answer  # extraction still serves evidence


def test_context_prompt_contains_blocks():
    prompt = context_prompt("q?", ["evidence one", "evidence two"])
    assert "Context:\n- evidence one\n\n- evidence two" in prompt
    assert "Question: q?" in prompt
    assert "I don't know based on provided documents." in prompt


def test_evidence_only_answer_empty_contexts():
    assert is_abstention(evidence_only_answer("q?", []))


def test_evidence_only_answer_picks_relevant():
    answer = evidence_only_answer(
        "what is the quarterly budget?",
        ["cooking recipes unrelated", "the quarterly budget is 42 million"],
    )
    assert "quarterly budget is 42 million" in answer


def test_local_answer_parses_prompt_blocks():
    prompt = (
        "Use only the following context to answer the question.\n\n"
        "Context:\n- the launch date is March 3\n\n"
        "Question: when is the launch?\n"
    )
    answer = local_answer(prompt)
    assert "March 3" in answer


def test_local_answer_without_prompt_structure():
    assert is_abstention(local_answer("bare text without markers"))


def test_generation_result_dataclass():
    r = GenerationResult(answer="a", mode=MODE_MODEL)
    assert r.degraded_reason is None
