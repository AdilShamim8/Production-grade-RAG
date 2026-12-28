"""Controlled local load test: latency distribution, throughput, errors.

Drives the real FastAPI app in-process with local providers and embedded
Qdrant — the no-cost configuration — using synthetic documents. Measures
end-to-end latency percentiles, throughput, and error rates for ingest
and query workloads, single- and multi-threaded. Results are written as
JSON (committed runs are actual measurements).

This is a single-process, in-process baseline: no external services, no
network hops. It measures the app's own overhead ceiling, not deployed
capacity — stated in the report.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_bootstrap  # noqa: E402,F401

os.environ.setdefault("EMBED_PROVIDER", "local")
os.environ.setdefault("LLM_PROVIDER", "local")
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:1")
# Capacity measurement must not be conflated with rate-limit behavior.
os.environ.setdefault("RAG_RATE_LIMIT_RPM", "0")
sys.path.insert(0, str(ROOT / "evals"))
from corpus import build_corpus  # noqa: E402


def _percentiles(samples: list[float]) -> dict:
    if not samples:
        return {}
    ordered = sorted(samples)

    def pct(p: float) -> float:
        idx = min(int(len(ordered) * p), len(ordered) - 1)
        return round(ordered[idx], 2)

    return {
        "count": len(ordered),
        "mean_ms": round(statistics.fmean(ordered), 2),
        "p50_ms": pct(0.50),
        "p90_ms": pct(0.90),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
        "max_ms": round(ordered[-1], 2),
    }


def run_load(
    n_queries: int, n_ingests: int, threads: int
) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="rag_load_"))
    os.environ["QDRANT_PATH"] = str(tmp / "qdrant")
    os.environ["QDRANT_COLLECTION"] = "load_test_docs"
    os.environ["UPLOADS_DIR"] = str(tmp / "uploads")
    os.environ["RAG_STATUS_FILE"] = str(tmp / "status.json")

    import rag_engine.core.vector_store as vs

    vs._shared_store = None
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)
    uploads = tmp / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    docs = build_corpus()[:6]
    for doc in docs:
        path = uploads / doc.filename
        path.write_text(doc.body, encoding="utf-8")

    questions = [
        "What is the quarterly budget of ACME?",
        "When is the Borealis launch scheduled?",
        "How long are backups retained?",
        "What uptime does the product SLA commit to?",
    ]

    # --- warmup (index the corpus once, prime caches) -------------------
    for doc in docs:
        client.post("/api/local-ingest", json={"pdf_path": str(uploads / doc.filename)})

    # --- query load ------------------------------------------------------
    query_latencies: list[float] = []
    query_errors = 0
    lock = threading.Lock()

    def query_worker(count: int) -> None:
        nonlocal query_errors
        local_latencies = []
        local_errors = 0
        for i in range(count):
            q = questions[i % len(questions)]
            started = time.perf_counter()
            try:
                response = client.post(
                    "/api/local-query-ai", json={"question": q, "top_k": 5}
                )
                if response.status_code != 200:
                    local_errors += 1
            except Exception:  # noqa: BLE001
                local_errors += 1
            local_latencies.append((time.perf_counter() - started) * 1000)
        with lock:
            query_latencies.extend(local_latencies)
            query_errors += local_errors

    started_wall = time.perf_counter()
    if threads <= 1:
        query_worker(n_queries)
    else:
        per_thread = n_queries // threads
        workers = [
            threading.Thread(target=query_worker, args=(per_thread,))
            for _ in range(threads)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
    query_wall_s = time.perf_counter() - started_wall

    # --- ingest load (duplicate-safe re-ingestions) ----------------------
    ingest_latencies: list[float] = []
    ingest_errors = 0
    for _ in range(n_ingests):
        doc = docs[_ % len(docs)]
        started = time.perf_counter()
        try:
            response = client.post(
                "/api/local-ingest", json={"pdf_path": str(uploads / doc.filename)}
            )
            if response.status_code != 200:
                ingest_errors += 1
        except Exception:  # noqa: BLE001
            ingest_errors += 1
        ingest_latencies.append((time.perf_counter() - started) * 1000)

    return {
        "kind": "load-test",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "providers": "local hash embeddings + extractive answering",
            "storage": "embedded qdrant (in-process)",
            "documents": len(docs),
            "threads": threads,
            "scope": "single-process in-process baseline; measures app "
            "overhead ceiling, not deployed capacity",
        },
        "queries": {
            "n": n_queries,
            **_percentiles(query_latencies),
            "errors": query_errors,
            "throughput_per_s": round(n_queries / query_wall_s, 2),
        },
        "ingests": {
            "n": n_ingests,
            **_percentiles(ingest_latencies),
            "errors": ingest_errors,
            "note": "duplicate-safe: content-hash detection short-circuits "
            "re-ingestions of identical bytes",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--ingests", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report = run_load(args.queries, args.ingests, args.threads)
    out = Path(args.out) if args.out else (
        ROOT / "evals" / "reports" / f"{datetime.now().date()}-load-test.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(report, indent=2)[:1800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
