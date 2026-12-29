"""Multi-provider answer generation with transparent degradation.

Ports the generation routing from the root ``main.py`` into the engine and
adds the honesty contract (gap G-017): a degraded answer is *labeled*.
``generate_answer_with_mode`` reports one of:

- ``model``        — a provider actually generated the answer;
- ``extractive``   — deterministic evidence extraction (local mode);
- ``fallback``     — the requested provider failed and we degraded to
                     extraction, with the failure reason attached.

The legacy ``generate_answer(str) -> str`` contract is kept for
compatibility with the root app and existing callers.
"""

from __future__ import annotations

import importlib
import logging
import re
from dataclasses import dataclass
from functools import lru_cache

import requests

from rag_engine.core.embeddings import retry_transient
from rag_engine.core.retrieval import (
    compact_spaced_letters,
    extract_keywords,
    is_skill_question,
    keyword_overlap,
    normalize_for_match,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a strict retrieval assistant. "
    "Answer ONLY from provided context. "
    "If context does not contain the answer, reply exactly: "
    "I don't know based on provided documents. "
    "Do not invent facts or skills."
)

MODE_MODEL = "model"
MODE_EXTRACTIVE = "extractive"
MODE_FALLBACK = "fallback"


@dataclass
class GenerationResult:
    answer: str
    mode: str
    degraded_reason: str | None = None


# ---------------------------------------------------------------------------
# Deterministic evidence-only answering (local / fallback modes)
# ---------------------------------------------------------------------------


def evidence_only_answer(question: str, contexts: list[str]) -> str:
    """Best-effort extraction from retrieved evidence; never invents.

    Abstention gate (G-018): when no retrieved chunk shares any keyword
    with the question, the honest answer is the canonical abstention —
    not the first chunk regardless of relevance.
    """
    cleaned = [compact_spaced_letters(c.strip()) for c in contexts if c and c.strip()]
    if not cleaned:
        return ABSTENTION_ANSWER

    keywords = extract_keywords(question)
    is_skill = is_skill_question(question)
    scored: list[tuple[float, str]] = []
    for chunk in cleaned:
        norm = normalize_for_match(chunk)
        overlap = keyword_overlap(keywords, chunk)
        marker_bonus = 0
        if is_skill and any(
            marker in norm
            for marker in (
                "skill", "skills", "experience", "python", "machine",
                "llm", "ai", "tool", "framework",
            )
        ):
            marker_bonus = 1
        scored.append(((overlap * 3.0) + marker_bonus, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    snippets: list[str] = []
    for _score, chunk in scored:
        if _score <= 0:
            continue  # zero-evidence chunks are not evidence for this query
        snippet = chunk.replace("\n", " ").strip()[:220]
        if snippet and snippet not in snippets:
            snippets.append(snippet)
        if len(snippets) >= 4:
            break

    if not snippets:
        return ABSTENTION_ANSWER

    bullet_lines = "\n".join(f"- {s}" for s in snippets)
    if is_skill:
        return (
            "I am using strict evidence-only mode. I can only report skills "
            f"explicitly present in retrieved context:\n{bullet_lines}"
        )
    return f"I am using strict evidence-only mode. Relevant evidence:\n{bullet_lines}"


_PROMPT_NUMBER = re.compile(r"^\s*\[\d+\]\s*")


def local_answer(user_content: str) -> str:
    """Extract the context/question blocks from a rendered RAG prompt.

    Context lines arrive numbered by the citation prompt ("[1] text") —
    the numbering is prompt scaffolding, not document content, and is
    stripped before extraction so quoted evidence stays clean.
    """
    marker = "Context:\n"
    q_marker = "\n\nQuestion:"
    if marker in user_content and q_marker in user_content:
        context_block = user_content.split(marker, 1)[1].split(q_marker, 1)[0].strip()
        question = (
            user_content.split(q_marker, 1)[1].strip().splitlines()[0]
            if q_marker in user_content
            else ""
        )
        lines = [
            _PROMPT_NUMBER.sub("", line.strip("- ").strip())
            for line in context_block.splitlines()
            if line.strip()
        ]
        return evidence_only_answer(question, lines)
    return ABSTENTION_ANSWER


def context_prompt(question: str, contexts: list[str]) -> str:
    """Render the RAG user prompt (root-app format, shared by all modes)."""
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    return (
        "Use only the following context to answer the question.\n"
        "If answer is not present in context, reply exactly: "
        "I don't know based on provided documents.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )


# ---------------------------------------------------------------------------
# Provider routing
# ---------------------------------------------------------------------------


def reset_provider_caches() -> None:
    """Clear cached provider clients (test/refresh hook)."""
    _openai_llm_client.cache_clear()
    _claude_client.cache_clear()


@lru_cache(maxsize=4)
def _openai_llm_client(api_key: str, timeout_s: float = 30.0):
    """Cached client: connection reuse instead of a new client per call."""
    from openai import OpenAI

    return OpenAI(api_key=api_key, timeout=timeout_s)


def _generate_openai(user_content: str, settings) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
    client = _openai_llm_client(
        settings.openai_api_key, settings.provider_timeout_s
    )

    def _call():
        return client.chat.completions.create(
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

    response = retry_transient(_call)
    return (response.choices[0].message.content or "").strip()


def _generate_gemini(user_content: str, settings) -> str:
    try:
        genai = importlib.import_module("google.generativeai")
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Gemini support requires google-generativeai. "
            "Install it with: pip install google-generativeai"
        ) from exc
    api_key = settings.gemini_api_key
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is required for LLM_PROVIDER=gemini"
        )
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=settings.gemini_model,
        system_instruction=SYSTEM_PROMPT,
    )
    response = model.generate_content(user_content)
    return (response.text or "").strip()


@lru_cache(maxsize=4)
def _claude_client(api_key: str, timeout_s: float = 30.0):
    """Cached client: connection reuse instead of a new client per call."""
    import anthropic

    return anthropic.Anthropic(api_key=api_key, timeout=timeout_s)


def _generate_claude(user_content: str, settings) -> str:
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for LLM_PROVIDER=claude")
    client = _claude_client(
        settings.anthropic_api_key, settings.provider_timeout_s
    )

    def _call():
        return client.messages.create(
            model=settings.claude_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )

    response = retry_transient(_call)
    text_blocks = [
        b.text for b in response.content if getattr(b, "type", "") == "text"
    ]
    return "\n".join(text_blocks).strip()


def _generate_ollama(user_content: str, settings) -> str:
    headers = {}
    if settings.ollama_api_key:
        headers = {"Authorization": f"Bearer {settings.ollama_api_key}"}
    response = requests.post(
        f"{settings.ollama_base_url}/api/chat",
        headers=headers,
        timeout=settings.provider_timeout_s,
        json={
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {"temperature": settings.llm_temperature},
        },
    )
    response.raise_for_status()
    content = response.json().get("message", {}).get("content", "").strip()
    if not content:
        raise ValueError("Ollama returned empty content")
    return content


def generate_answer_with_mode(user_content: str) -> GenerationResult:
    """Generate an answer; report *how* it was produced (never fake it)."""
    from rag_engine.config import get_settings

    settings = get_settings()
    provider = settings.llm_provider

    if provider == "local":
        return GenerationResult(
            answer=local_answer(user_content), mode=MODE_EXTRACTIVE
        )

    if provider == "ollama":
        try:
            return GenerationResult(
                answer=_generate_ollama(user_content, settings), mode=MODE_MODEL
            )
        except Exception as exc:
            logger.warning(
                "Ollama generation failed (%s); degrading to evidence-only "
                "extraction (labeled fallback).",
                exc,
            )
            return GenerationResult(
                answer=local_answer(user_content),
                mode=MODE_FALLBACK,
                degraded_reason=f"ollama generation failed: {exc}",
            )

    try:
        if provider == "openai":
            answer = _generate_openai(user_content, settings)
        elif provider == "gemini":
            answer = _generate_gemini(user_content, settings)
        elif provider in ("claude", "anthropic"):
            answer = _generate_claude(user_content, settings)
        else:
            raise ValueError(
                "Unsupported LLM_PROVIDER. Use one of: openai, gemini, "
                "claude, ollama, local"
            )
        return GenerationResult(answer=answer, mode=MODE_MODEL)
    except Exception as exc:
        # Root-app parity: remote provider failures fall back to labeled
        # extraction instead of surfacing a raw error to the UI.
        logger.warning(
            "%s generation failed (%s); degrading to evidence-only "
            "extraction (labeled fallback).",
            provider,
            exc,
        )
        return GenerationResult(
            answer=local_answer(user_content),
            mode=MODE_FALLBACK,
            degraded_reason=f"{provider} generation failed: {exc}",
        )


def generate_answer(user_content: str) -> str:
    """Legacy string contract (root app compatibility)."""
    return generate_answer_with_mode(user_content).answer


ABSTENTION_ANSWER = "I don't know based on provided documents."


def is_abstention(answer: str) -> bool:
    """True when the answer is the canonical abstention sentence."""
    return answer.strip() == ABSTENTION_ANSWER
