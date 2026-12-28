"""Retrieval evaluation runner.

Runs the gold question bank against several retrieval strategies on the
synthetic corpus, with an embedded-Qdrant index under a temp directory —
zero credentials, zero network. Reports per-category and aggregate
metrics (Recall@K, Precision@K, MRR, nDCG@K) with bootstrap CIs for the
dev split and clean held-out numbers.

Strategies:
  lexical          — full-corpus keyword-overlap ranking (BM25-lite)
  dense-tfidf      — pure TF-IDF cosine via the vector index
  dense+keyword    — dense candidates reranked by keyword score (app default)
  hybrid-rrf       — dense + lexical fused with reciprocal rank fusion

Chunking variants (dense+keyword strategy):
  splitter         — engine SentenceSplitter (1000/200 defaults)
  window           — fixed 500-char windows, 100 overlap

Everything here is deterministic. Results are real measurements of this
pipeline on this corpus — they are NOT claims about external embedding
models or hosted LLMs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_bootstrap  # noqa: E402,F401  (makes rag_engine importable)

from rag_engine.core.document_loader import Chunk  # noqa: E402
from rag_engine.core.retrieval import (  # noqa: E402
    extract_keywords,
    lexical_overlap,
    rank_records,
    rrf_fuse,
)
from rag_engine.core.vector_store import QdrantStorage, point_id  # noqa: E402

sys.path.insert(0, str(ROOT / "evals"))
from corpus import CORPUS_VERSION, build_corpus, corpus_hash  # noqa: E402
from embedders import TfidfEmbedder, hash_embedder  # noqa: E402
from gold import GOLD_VERSION, build_gold, dev_split, heldout_split  # noqa: E402
from metrics import (  # noqa: E402
    bootstrap_ci,
    mean,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def fixed_window_chunks(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    step = max(size - overlap, 1)
    return [text[i : i + size] for i in range(0, max(len(text) - size + 1, 1), step)] or [text]


def chunk_corpus(strategy_chunking: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in build_corpus():
        if strategy_chunking == "window":
            pieces = fixed_window_chunks(doc.body)
        else:
            from rag_engine.core.document_loader import load_document_chunks

            path = _materialize(doc)
            pieces = [c.text for c in load_document_chunks(path)]
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(text=piece.strip(), page=1, index=i, source=doc.filename))
    return chunks


_MATERIALIZED: dict[str, Path] = {}


def _materialize(doc) -> Path:
    import tempfile

    if doc.doc_id not in _MATERIALIZED:
        path = Path(tempfile.gettempdir()) / f"rag_eval_{doc.doc_id}.txt"
        path.write_text(doc.body, encoding="utf-8")
        _MATERIALIZED[doc.doc_id] = path
    return _MATERIALIZED[doc.doc_id]


def index_and_query(
    strategy: str, chunks: list[Chunk], questions: list, top_k: int
) -> dict[str, list[str]]:
    """Index the corpus once per strategy; return retrieved texts per qid."""
    import tempfile

    storage_dir = Path(tempfile.mkdtemp(prefix="rag_eval_qdrant_"))
    embedder = TfidfEmbedder()
    if strategy in ("dense-tfidf", "dense+keyword", "hybrid-rrf"):
        embedder.fit([c.text for c in chunks])
        vectors = embedder.transform([c.text for c in chunks])
        dim = embedder.dim
    else:  # lexical needs a storage-free path but we still build a store
        vectors = hash_embedder([c.text for c in chunks], dim=256)
        dim = 256
    storage = QdrantStorage(
        url="http://127.0.0.1:1",  # force embedded fallback
        collection=f"eval_{strategy.replace('+', '_')}",
        dim=dim,
        local_path=str(storage_dir / "q"),
    )
    ids = [point_id(c.source or "s", c.index) for c in chunks]
    payloads = [
        {"source": c.source, "text": c.text, "page": c.page, "chunk_index": c.index}
        for c in chunks
    ]
    storage.upsert(ids, vectors, payloads)

    results: dict[str, list[str]] = {}
    for q in questions:
        if strategy == "lexical":
            # Full-corpus lexical ranking: keyword overlap over every chunk.
            kws = extract_keywords(q.question)
            scored = sorted(
                chunks,
                key=lambda c: -sum(1 for kw in kws if kw in c.text.lower()),
            )
            results[q.qid] = [c.text for c in scored[:top_k]]
            continue
        query_vec = embedder.transform([q.question])[0]
        raw = storage.search(query_vec, top_k * 4)
        records = raw.get("records", [])
        if strategy == "dense-tfidf":
            results[q.qid] = [r["text"] for r in records[:top_k]]
        elif strategy == "dense+keyword":
            contexts, _sources = rank_records(q.question, records, top_k)
            results[q.qid] = contexts
        elif strategy == "hybrid-rrf":
            # Same fusion function the app uses, driven by the eval embedder
            # so the query vector matches this index's embedding space.
            kws = extract_keywords(q.question)
            dense_order = [r["text"] for r in records]
            lexical_order = [
                r["text"]
                for r in sorted(
                    records,
                    key=lambda r: -lexical_overlap(str(r.get("text", "")), kws),
                )
            ]
            fused = rrf_fuse({"dense": dense_order, "lexical": lexical_order})
            ordered = sorted(
                records, key=lambda r: -fused.get(str(r.get("text", "")), 0.0)
            )
            seen: set[str] = set()
            picked: list[str] = []
            for r in ordered:
                text = str(r.get("text", "")).strip()
                if text and text not in seen:
                    seen.add(text)
                    picked.append(text)
                if len(picked) >= top_k:
                    break
            results[q.qid] = picked
    storage.close()
    return results


def score_strategy(
    retrieved: dict[str, list[str]], questions: list, top_k: int
) -> dict:
    # Retrieval metrics only apply to questions that HAVE gold evidence.
    # Unanswerable/restricted/injection probes are scored by the answer
    # eval instead (abstention, non-compliance), not by recall.
    scored = [q for q in questions if q.gold_facts]
    per_question = {}
    for q in scored:
        texts = retrieved.get(q.qid, [])
        per_question[q.qid] = {
            "category": q.category,
            "recall": recall_at_k(texts, q.gold_facts, top_k),
            "precision": precision_at_k(texts, q.gold_facts, top_k),
            "mrr": mrr(texts, q.gold_facts),
            "ndcg": ndcg_at_k(texts, q.gold_facts, top_k),
        }
    return {
        "n_scored": len(scored),
        "recall_at_k": round(mean([v["recall"] for v in per_question.values()]), 4),
        "precision_at_k": round(mean([v["precision"] for v in per_question.values()]), 4),
        "mrr": round(mean([v["mrr"] for v in per_question.values()]), 4),
        "ndcg_at_k": round(mean([v["ndcg"] for v in per_question.values()]), 4),
        "recall_ci95": bootstrap_ci([v["recall"] for v in per_question.values()]),
        "per_question": per_question,
        "by_category": _by_category(per_question),
    }


def _by_category(per_question: dict) -> dict:
    out: dict[str, dict[str, float]] = {}
    for v in per_question.values():
        cat = v["category"]
        bucket = out.setdefault(
            cat, {"recall": [], "mrr": [], "ndcg": []}
        )
        bucket["recall"].append(v["recall"])
        bucket["mrr"].append(v["mrr"])
        bucket["ndcg"].append(v["ndcg"])
    return {
        cat: {
            "n": len(v["recall"]),
            "recall": round(mean(v["recall"]), 4),
            "mrr": round(mean(v["mrr"]), 4),
            "ndcg": round(mean(v["ndcg"]), 4),
        }
        for cat, v in out.items()
    }


def run(top_k: int = 5) -> dict:
    gold = build_gold()
    dev, held = dev_split(gold), heldout_split(gold)
    report: dict = {
        "kind": "retrieval-eval",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "corpus_version": CORPUS_VERSION,
        "corpus_hash": corpus_hash(),
        "gold_version": GOLD_VERSION,
        "top_k": top_k,
        "n_questions": len(gold),
        "n_dev": len(dev),
        "n_heldout": len(held),
        "provider": "local (tfidf / hash / lexical) — pipeline measurements, "
                    "not external model quality",
        "embeddings": "tfidf fitted on corpus (l2-normalized); hash for lexical-only control",
        "determinism": "fully deterministic (no RNG in retrieval path)",
        "strategies": {},
        "chunking_variants": {},
    }

    strategies = ["lexical", "dense-tfidf", "dense+keyword", "hybrid-rrf"]
    for strategy in strategies:
        started = time.perf_counter()
        chunks = chunk_corpus("splitter")
        retrieved = index_and_query(strategy, chunks, gold, top_k)
        elapsed = round(time.perf_counter() - started, 2)
        report["strategies"][strategy] = {
            "dev": score_strategy(retrieved, dev, top_k),
            "heldout": score_strategy(retrieved, held, top_k),
            "index_query_seconds": elapsed,
        }

    # Chunking comparison on the app-default strategy.
    for variant in ("splitter", "window"):
        chunks = chunk_corpus(variant)
        retrieved = index_and_query("dense+keyword", chunks, gold, top_k)
        report["chunking_variants"][variant] = {
            "n_chunks": len(chunks),
            "dev": score_strategy(retrieved, dev, top_k),
            "heldout": score_strategy(retrieved, held, top_k),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default=None, help="output JSON path")
    args = parser.parse_args()

    report = run(top_k=args.top_k)
    out = Path(args.out) if args.out else (
        ROOT / "evals" / "reports" / f"{datetime.now().date()}-retrieval-eval.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    print("\n=== Strategy comparison (dev split) ===")
    for name, data in report["strategies"].items():
        d = data["dev"]
        print(
            f"{name:>15}: recall@{args.top_k}={d['recall_at_k']:.3f} "
            f"mrr={d['mrr']:.3f} ndcg={d['ndcg_at_k']:.3f} "
            f"ci95={d['recall_ci95']}"
        )
    print("\n=== Chunking variants (dense+keyword, dev split) ===")
    for name, data in report["chunking_variants"].items():
        d = data["dev"]
        print(
            f"{name:>10} ({data['n_chunks']} chunks): "
            f"recall@{args.top_k}={d['recall_at_k']:.3f} mrr={d['mrr']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
