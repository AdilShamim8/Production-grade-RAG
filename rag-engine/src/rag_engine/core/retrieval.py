"""Retrieval: query embedding, scoped search, keyword-aware ranking.

Consolidates the ranking heuristics that lived inline in the root
``main.py`` into the engine (single source of truth — gap G-028), while
fixing the source-scoping bug (G-031): the source hint is pushed into the
Qdrant query as a payload filter *before* the top-K cut instead of being
applied to an already-truncated result list in Python.
"""

from __future__ import annotations

import os
import re
import time
from collections import OrderedDict

from rag_engine.core.embeddings import embed_query

# ---------------------------------------------------------------------------
# Query-result cache (bounded, TTL, invalidated on writes)
# ---------------------------------------------------------------------------


class QueryCache:
    """Bounded LRU with TTL for retrieval results.

    Keyed by (question, top_k, source, owner): identical queries within
    the TTL window skip embedding + search entirely. All entries are
    invalidated when the index changes (ingestion, deletion) so stale
    evidence can never be served.
    """

    def __init__(self, max_entries: int = 128, ttl_s: float | None = None):
        self.max_entries = max_entries
        self._ttl_s = ttl_s
        self._entries: "OrderedDict[tuple, tuple[float, dict]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def ttl_s(self) -> float:
        if self._ttl_s is not None:
            return self._ttl_s
        try:
            return float(os.getenv("RAG_QUERY_CACHE_TTL_S", "60"))
        except ValueError:
            return 60.0

    def get(self, key: tuple) -> dict | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        stored_at, value = entry
        if time.monotonic() - stored_at > self.ttl_s:
            self._entries.pop(key, None)
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: tuple, value: dict) -> None:
        self._entries[key] = (time.monotonic(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def invalidate_all(self) -> None:
        self._entries.clear()

    def stats(self) -> dict:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "ttl_s": self.ttl_s,
        }


_query_cache = QueryCache()


def invalidate_query_cache() -> None:
    """Call after any index write; stale evidence must never be served."""
    _query_cache.invalidate_all()


def query_cache_stats() -> dict:
    return _query_cache.stats()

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


def keyword_overlap(keywords: list[str], text: str) -> int:
    """Count keyword hits in text using safe token matching.

    The inherited heuristic used substring matching (``kw in text``),
    which produced false relevance: 'out' matched 'without', 'set'
    matched 'asset', filler text outscored real evidence. Token-exact
    matching plus prefix stems (len>=5: 'quarter' matches 'quarterly')
    keeps legitimate morphological matches without substring accidents.
    """
    tokens = set(normalize_for_match(text).split())
    count = 0
    for kw in keywords:
        if kw in tokens:
            count += 1
        elif len(kw) >= 5 and any(t.startswith(kw) for t in tokens):
            count += 1
    return count


def is_skill_question(question: str) -> bool:
    q = normalize_for_match(question)
    markers = (
        "skill", "skills", "tech", "technology", "stack", "tool", "tools",
        "experience", "expertise",
    )
    return any(marker in q for marker in markers)


def _shingles(text: str, size: int = 5) -> set[str]:
    tokens = normalize_for_match(text).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _near_duplicate(a: str, b: str, threshold: float = 0.8) -> bool:
    """Jaccard similarity over 5-gram shingles; True when highly similar."""
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return False
    return len(sa & sb) / len(sa | sb) >= threshold


def rank_records(question: str, records: list[dict], top_k: int) -> tuple[list[str], list[str]]:
    """Keyword-overlap + skill-marker + vector score ranking (root heuristic).

    Near-duplicate evidence (Jaccard >= 0.8 over 5-gram shingles) is
    suppressed so redundant fragments cannot consume the context budget.
    """
    if not records:
        return [], []

    keywords = extract_keywords(question)
    is_skill = is_skill_question(question)

    def _score(record: dict) -> float:
        text = str(record.get("text", ""))
        overlap = keyword_overlap(keywords, text)
        skill_bonus = 0
        if is_skill and any(
            marker in normalize_for_match(text)
            for marker in (
                "skill", "skills", "technical", "technology",
                "stack", "tool", "experience",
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
        if any(_near_duplicate(text, kept) for kept in selected_contexts):
            continue  # redundant fragment; budget belongs to novel evidence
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
    owner: str | None = None,
) -> dict:
    """Search + rank. Returns ``{"contexts": [...], "sources": [...]}``.

    ``source_hint`` is pushed down as a Qdrant payload filter (fixes the
    case where a hinted document was pushed out of the raw top-K window by
    other documents before Python-side filtering could rescue it).
    """
    if storage is None:
        from rag_engine.core.vector_store import get_qdrant_storage

        storage = get_qdrant_storage()

    cache_key = (
        question,
        int(top_k),
        source_hint,
        owner,
        getattr(storage, "collection", ""),
    )
    if getattr(storage, "mode", "injected") != "injected":  # fakes bypass
        cached = _query_cache.get(cache_key)
        if cached is not None:
            return cached

    query_vec = embed_query(question)
    search_limit = min(
        max(int(top_k), 12 if is_skill_question(question) else int(top_k)),
        20,
    )
    raw = storage.search(
        query_vec, search_limit, source=source_hint or None, owner=owner
    )
    records = raw.get("records", []) if isinstance(raw, dict) else []

    # Python-side case-insensitive fallback (root-app compatibility for
    # hints typed with different casing than the stored source id).
    if source_hint and not records and isinstance(raw, dict):
        hint_norm = source_hint.strip().lower()
        # Re-run unfiltered and post-filter by normalized source.
        wide = storage.search(query_vec, search_limit, owner=owner)
        records = [
            r
            for r in (wide.get("records", []) if isinstance(wide, dict) else [])
            if str(r.get("source", "")).strip().lower() == hint_norm
        ]

    result: dict | None = None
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
            result = {
                "contexts": contexts,
                "sources": sources,
                "records": ranked_records,
                "method": "dense+keyword",
            }

    if result is None:
        result = {
            "contexts": raw.get("contexts", [])[: int(top_k)] if isinstance(raw, dict) else [],
            "sources": raw.get("sources", []) if isinstance(raw, dict) else [],
            "records": raw.get("records", [])[: int(top_k)] if isinstance(raw, dict) else [],
            "method": "raw-dense",
        }
    if getattr(storage, "mode", "injected") != "injected":
        _query_cache.put(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# Hybrid retrieval: RRF fusion of dense and lexical rankings
# ---------------------------------------------------------------------------


def lexical_overlap(text: str, keywords: list[str]) -> int:
    """How many query keywords appear in the text (safe token matching)."""
    return keyword_overlap(keywords, text)


def rrf_fuse(rankings: dict[str, list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal-rank-fusion score per candidate text.

    ``rankings`` maps a signal name to its best-first ordering of texts.
    RRF is rank-based, so signals with incomparable scores (vector
    cosine vs keyword counts) fuse cleanly.
    """
    scores: dict[str, float] = {}
    for ranking in rankings.values():
        for rank, text in enumerate(ranking, start=1):
            scores[text] = scores.get(text, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search_contexts(
    question: str,
    top_k: int,
    source_hint: str | None = None,
    storage=None,
    owner: str | None = None,
    candidate_multiplier: int | None = None,
) -> dict:
    """Dense candidate superset + lexical ranking fused with RRF.

    Honest scope note: candidates come from the dense retriever, so this
    improves *ordering* by fusing lexical agreement with vector
    similarity; it cannot rescue documents the dense retriever missed.
    The evaluation suite measures exactly this delta (dense vs hybrid).
    """
    if storage is None:
        from rag_engine.core.vector_store import get_qdrant_storage

        storage = get_qdrant_storage()

    settings_multiplier = 4
    try:
        from rag_engine.config import get_settings

        settings_multiplier = get_settings().retrieval_search_multiplier
    except Exception:  # pragma: no cover - config always importable in-app
        pass
    multiplier = candidate_multiplier or settings_multiplier
    limit = min(max(int(top_k) * multiplier, int(top_k)), 50)

    query_vec = embed_query(question)
    raw = storage.search(
        query_vec, limit, source=source_hint or None, owner=owner
    )
    records = raw.get("records", []) if isinstance(raw, dict) else []
    if not records:
        return {"contexts": [], "sources": [], "records": [], "method": "hybrid_rrf"}

    keywords = extract_keywords(question)

    # Dense ranking: Qdrant returns score-ordered results.
    dense_order = [str(r.get("text", "")) for r in records]
    # Lexical ranking: keyword overlap, dense score as tiebreak.
    lexical_order = [
        str(r.get("text", ""))
        for r in sorted(
            records,
            key=lambda r: (
                -lexical_overlap(str(r.get("text", "")), keywords),
                -(r.get("score") or 0.0),
            ),
        )
    ]

    fused = rrf_fuse({"dense": dense_order, "lexical": lexical_order})
    ordered_records = sorted(
        records, key=lambda r: -fused.get(str(r.get("text", "")), 0.0)
    )

    contexts: list[str] = []
    sources: list[str] = []
    ranked_records: list[dict] = []
    seen: set[str] = set()
    for record in ordered_records:
        text = str(record.get("text", "")).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        contexts.append(text)
        ranked_records.append(record)
        src = str(record.get("source", ""))
        if src and src not in sources:
            sources.append(src)
        if len(contexts) >= int(top_k):
            break

    return {
        "contexts": contexts,
        "sources": sources,
        "records": ranked_records,
        "method": "hybrid_rrf",
    }


# ---------------------------------------------------------------------------
# Context budgeting
# ---------------------------------------------------------------------------


def apply_context_budget(
    contexts: list[str], records: list[dict], budget_chars: int | None = None
) -> tuple[list[str], list[dict], int]:
    """Trim whole chunks (never partial text) until under the budget.

    Returns (contexts, records, chars_kept). The budget protects the
    prompt from unbounded growth when top_k is large or chunks are huge.
    At least one chunk is always kept so empty-context degenerate prompts
    cannot occur while evidence exists.
    """
    if budget_chars is None:
        from rag_engine.config import get_settings

        budget_chars = get_settings().context_budget_chars
    kept_contexts: list[str] = []
    kept_records: list[dict] = []
    total = 0
    for context, record in zip(contexts, records):
        if kept_contexts and total + len(context) > budget_chars:
            break
        kept_contexts.append(context)
        kept_records.append(record)
        total += len(context)
    return kept_contexts, kept_records, total
