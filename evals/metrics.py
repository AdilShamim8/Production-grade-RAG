"""Retrieval metrics: Recall@K, Precision@K, MRR, nDCG (binary relevance)."""

from __future__ import annotations

import math


def _relevant_marks(retrieved_texts: list[str], gold_facts: list[str]) -> list[bool]:
    """A retrieved chunk is relevant when it contains any gold fact marker."""
    gold = set(gold_facts)
    return [
        any(f"[{g}]" in text or f"({g})" in text or g in text for g in gold)
        if gold
        else False
        for text in retrieved_texts
    ]


def recall_at_k(retrieved: list[str], gold_facts: list[str], k: int) -> float:
    if not gold_facts:
        return 0.0
    marks = _relevant_marks(retrieved[:k], gold_facts)
    # Recall over *distinct gold facts found* in the top-k window.
    found = set()
    for text in retrieved[:k]:
        for g in gold_facts:
            if g in text:
                found.add(g)
    return len(found) / len(gold_facts)


def precision_at_k(retrieved: list[str], gold_facts: list[str], k: int) -> float:
    if not retrieved:
        return 0.0
    marks = _relevant_marks(retrieved[:k], gold_facts)
    hits = sum(marks)
    return hits / min(k, len(retrieved)) if retrieved else 0.0


def mrr(retrieved: list[str], gold_facts: list[str]) -> float:
    if not gold_facts:
        return 0.0
    marks = _relevant_marks(retrieved, gold_facts)
    for rank, mark in enumerate(marks, start=1):
        if mark:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], gold_facts: list[str], k: int) -> float:
    if not gold_facts:
        return 0.0
    marks = _relevant_marks(retrieved[:k], gold_facts)
    dcg = sum(mark / math.log2(rank + 1) for rank, mark in enumerate(marks, start=1))
    ideal_hits = min(len(gold_facts), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean. Small-n caveat applies."""
    import random

    rng = random.Random(seed)
    if not values:
        return 0.0, 0.0
    stats = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in values]
        stats.append(mean(sample))
    stats.sort()
    lo = stats[int(0.025 * len(stats))]
    hi = stats[int(0.975 * len(stats))]
    return round(lo, 4), round(hi, 4)
