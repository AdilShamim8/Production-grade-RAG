"""Retrieval: query embedding, scoped search, keyword-aware ranking.

Consolidates the ranking heuristics that lived inline in the root
``main.py`` into the engine (single source of truth — gap G-028), while
fixing the source-scoping bug (G-031): the source hint is pushed into the
Qdrant query as a payload filter *before* the top-K cut instead of being
applied to an already-truncated result list in Python.
"""

from __future__ import annotations

import re

from rag_engine.core.embeddings import embed_query

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "for", "in", "on", "at",
    "by", "from", "with", "is", "are", "was", "were", "be", "as", "this",
    "that", "it", "about", "tell", "me", "all", "your", "you", "their",
    "my", "our", "resume", "pdf",
}

_SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b")


def compact_spaced_letters(text: str) -> str:
    """Collapse OCR-style spaced words: ``A c h i e v e d`` -> ``Achieved``."""
    return _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), text)


def normalize_for_match(text: str) -> str:
    compact = compact_spaced_letters(text).lower()
    return re.sub(r"[^a-z0-9]+", " ", compact).strip()


def extract_keywords(question: str) -> list[str]:
    tokens = [
        t
        for t in normalize_for_match(question).split()
        if len(t) >= 3 and t not in _STOPWORDS
    ]
    ordered: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def is_skill_question(question: str) -> bool:
    q = normalize_for_match(question)
    markers = (
        "skill", "skills", "tech", "technology", "stack", "tool", "tools",
        "experience", "expertise",
    )
    return any(marker in q for marker in markers)


def rank_records(question: str, records: list[dict], top_k: int) -> tuple[list[str], list[str]]:
    """Keyword-overlap + skill-marker + vector score ranking (root heuristic)."""
    if not records:
        return [], []

    keywords = extract_keywords(question)
    is_skill = is_skill_question(question)

    def _score(record: dict) -> float:
        text_norm = normalize_for_match(str(record.get("text", "")))
        overlap = sum(1 for kw in keywords if kw in text_norm)
        skill_bonus = 0
        if is_skill and any(
            marker in text_norm
            for marker in (
                "skill", "skills", "technical", "technology", "stack",
                "tool", "experience",
            )
        ):
            skill_bonus = 3
        vector_score = float(record.get("score") or 0.0)
        return (overlap * 5.0) + skill_bonus + vector_score

    ranked = sorted(
        list(enumerate(records)),
        key=lambda item: (_score(item[1]), -item[0]),
        reverse=True,
    )

    selected_contexts: list[str] = []
    selected_sources: list[str] = []
    seen_contexts: set[str] = set()

    for _, record in ranked:
        text = compact_spaced_letters(str(record.get("text", "")).strip())
        source = str(record.get("source", "")).strip()
        if not text or text in seen_contexts:
            continue
        seen_contexts.add(text)
        selected_contexts.append(text)
        if source and source not in selected_sources:
            selected_sources.append(source)
        if len(selected_contexts) >= top_k:
            break

    return selected_contexts, selected_sources


def search_contexts(
    question: str,
    top_k: int,
    source_hint: str | None = None,
    storage=None,
) -> dict:
    """Search + rank. Returns ``{"contexts": [...], "sources": [...]}``.

    ``source_hint`` is pushed down as a Qdrant payload filter (fixes the
    case where a hinted document was pushed out of the raw top-K window by
    other documents before Python-side filtering could rescue it).
    """
    if storage is None:
        from rag_engine.core.vector_store import get_qdrant_storage

        storage = get_qdrant_storage()

    query_vec = embed_query(question)
    search_limit = min(
        max(int(top_k), 12 if is_skill_question(question) else int(top_k)),
        20,
    )
    raw = storage.search(query_vec, search_limit, source=source_hint or None)
    records = raw.get("records", []) if isinstance(raw, dict) else []

    # Python-side case-insensitive fallback (root-app compatibility for
    # hints typed with different casing than the stored source id).
    if source_hint and not records and isinstance(raw, dict):
        hint_norm = source_hint.strip().lower()
        # Re-run unfiltered and post-filter by normalized source.
        wide = storage.search(query_vec, search_limit)
        records = [
            r
            for r in (wide.get("records", []) if isinstance(wide, dict) else [])
            if str(r.get("source", "")).strip().lower() == hint_norm
        ]

    if records:
        contexts, sources = rank_records(question, records, int(top_k))
        if contexts:
            # Keep the ranked record list so callers can build citations
            # with page/chunk provenance.
            ranked_records = [
                r
                for r in records
                if str(r.get("text", "")).strip() in contexts
            ]
            return {
                "contexts": contexts,
                "sources": sources,
                "records": ranked_records,
            }

    return {
        "contexts": raw.get("contexts", [])[: int(top_k)] if isinstance(raw, dict) else [],
        "sources": raw.get("sources", []) if isinstance(raw, dict) else [],
        "records": raw.get("records", [])[: int(top_k)] if isinstance(raw, dict) else [],
    }
