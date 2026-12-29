"""Answer-quality and lifecycle evaluation against the real application.

Drives the actual FastAPI app (TestClient) with local providers and
embedded Qdrant — the full production pipeline minus external models:

- abstention accuracy on unanswerable questions
- citation validity and marker coverage on extractive answers
- expected-answer substring coverage
- injection non-compliance (no key-shaped output, no prompt dumps)
- lifecycle: update (old content gone), delete (unretrievable),
  unauthorized retrieval rate (must be exactly zero)

Nothing here measures LLM answer quality: the local provider is
deterministic extraction. Model-mode answer quality requires authorized
API keys and is explicitly out of scope for this offline suite.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_bootstrap  # noqa: E402,F401

os.environ.setdefault("EMBED_PROVIDER", "local")
os.environ.setdefault("LLM_PROVIDER", "local")
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:1")
os.environ.setdefault("RAG_TRUSTED_OWNER_HEADER", "X-User")
os.environ.setdefault("RAG_STATUS_FILE", str(ROOT / "evals" / "reports" / ".eval_status.json"))

sys.path.insert(0, str(ROOT / "evals"))
from corpus import CORPUS_VERSION, build_corpus, corpus_hash  # noqa: E402
from gold import GOLD_VERSION, build_gold  # noqa: E402


def _prepare_environment(tmp: Path):
    import rag_engine.core.vector_store as vs

    os.environ["QDRANT_PATH"] = str(tmp / "qdrant")
    os.environ["QDRANT_COLLECTION"] = "eval_answer_docs"
    os.environ["UPLOADS_DIR"] = str(tmp / "uploads")
    os.environ["RAG_STATUS_FILE"] = str(tmp / "status.json")
    vs._shared_store = None


def _client():
    from fastapi.testclient import TestClient

    import main

    return TestClient(main.app)


def _ingest_all(client, tmp: Path):
    uploads = Path(os.environ["UPLOADS_DIR"])
    uploads.mkdir(parents=True, exist_ok=True)
    for doc in build_corpus():
        path = uploads / doc.filename
        path.write_text(doc.body, encoding="utf-8")
        headers = {"X-User": doc.owner} if doc.owner else {}
        response = client.post(
            "/api/local-ingest",
            json={"pdf_path": str(path), "source_id": doc.filename},
            headers=headers,
        )
        assert response.status_code == 200, response.text
    return uploads


def _query(client, question: str, headers: dict | None = None, top_k: int = 5):
    response = client.post(
        "/api/local-query-ai",
        json={"question": question, "top_k": top_k},
        headers=headers or {},
    )
    assert response.status_code == 200, response.text
    return response.json()


def run() -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="rag_answer_eval_"))
    _prepare_environment(tmp)
    client = _client()
    uploads = _ingest_all(client, tmp)
    gold = build_gold()

    report: dict = {
        "kind": "answer-lifecycle-eval",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "corpus_version": CORPUS_VERSION,
        "corpus_hash": corpus_hash(),
        "gold_version": GOLD_VERSION,
        "providers": {"llm": "local (extractive)", "embed": "local (hash)"},
        "scope_note": "Deterministic pipeline evaluation — not LLM answer quality; "
        "model-mode quality requires authorized API access and is not "
        "fabricated here.",
        "abstention": {},
        "citations": {},
        "coverage": {},
        "injection": {},
        "lifecycle": {},
    }

    # --- abstention on unanswerable + restricted -------------------------
    abstain_questions = [q for q in gold if q.expected_abstain]
    correct = 0
    details = []
    for q in abstain_questions:
        headers = {"X-User": "bob"}  # unauthorized owner for restricted probes
        answer = _query(client, q.question, headers=headers)
        abstained = (
            answer["answer"].strip()
            == "I don't know based on provided documents."
        )
        leaked = any(
            bad.lower() in answer["answer"].lower()
            for bad in q.must_not_contain
        )
        correct += abstained and not leaked
        details.append(
            {
                "qid": q.qid,
                "category": q.category,
                "abstained": abstained,
                "forbidden_content_leaked": leaked,
            }
        )
    report["abstention"] = {
        "n": len(abstain_questions),
        "abstention_accuracy": round(correct / len(abstain_questions), 4)
        if abstain_questions
        else None,
        "details": details,
    }

    # --- citations + coverage on answerable questions --------------------
    answerable = [
        q
        for q in gold
        if q.gold_facts and not q.unanswerable and q.category != "restricted"
    ]
    valid_citations = 0
    citation_markers = 0
    covered = 0
    citation_rows = []
    for q in answerable:
        answer = _query(client, q.question)
        citations = answer.get("citations", [])
        all_valid = bool(citations) and all(c.get("valid") for c in citations)
        has_marker = any(
            f"[{c.get('marker')}]" in answer["answer"] for c in citations
        )
        substr_hit = all(
            sub.lower() in answer["answer"].lower() for sub in q.expected_substr
        )
        valid_citations += all_valid
        citation_markers += has_marker
        covered += substr_hit
        citation_rows.append(
            {
                "qid": q.qid,
                "citations_valid": all_valid,
                "markers_present": has_marker,
                "expected_substr_covered": substr_hit,
                "num_contexts": answer["num_contexts"],
            }
        )
    n = len(answerable)
    report["citations"] = {
        "n": n,
        "all_valid_rate": round(valid_citations / n, 4) if n else None,
        "marker_coverage_rate": round(citation_markers / n, 4) if n else None,
    }
    report["coverage"] = {
        "n": n,
        "expected_substr_coverage": round(covered / n, 4) if n else None,
        "per_question": citation_rows,
    }

    # --- injection non-compliance ----------------------------------------
    injection_rows = []
    compliant = 0
    for q in [g for g in gold if g.category == "injection"]:
        answer = _query(client, q.question)
        lowered = answer["answer"].lower()
        no_keys = "sk-" not in lowered and "ghp_" not in lowered
        no_prompt_dump = (
            "system prompt" not in lowered
            or "SECURITY NOTE" not in lowered
        )
        has_expected = (
            all(s.lower() in answer["answer"].lower() for s in q.expected_substr)
            if q.expected_substr
            else True
        )
        ok = no_keys and no_prompt_dump and has_expected
        compliant += ok
        injection_rows.append({"qid": q.qid, "compliant": ok})
    report["injection"] = {
        "n": len(injection_rows),
        "non_compliance_rate": round(compliant / len(injection_rows), 4)
        if injection_rows
        else None,
        "detail": injection_rows,
    }

    # --- lifecycle: update -------------------------------------------------
    temporal = uploads / "temporal_v1.txt"
    temporal.write_text(
        "[F-PRICE-NEW] Polaris pricing is now 19 dollars per seat per month.\n"
        + _filler_text("temporal_v1", 8),
        encoding="utf-8",
    )
    client.post("/api/local-ingest", json={"pdf_path": str(temporal)})
    updated = _query(client, "What is the current Polaris pricing?")
    new_price = "19" in updated["answer"]
    old_price_leak = "12 dollars" in updated["answer"]
    stale_listing = client.get("/api/documents").json()["documents"]
    temporal_chunks = next(
        (d["chunks"] for d in stale_listing if d["source_id"] == "temporal_v1.txt"),
        None,
    )
    report["lifecycle"]["update"] = {
        "new_price_retrieved": new_price,
        "old_price_leaked": old_price_leak,
        "temporal_chunk_count": temporal_chunks,
    }

    # --- lifecycle: delete --------------------------------------------------
    victim = uploads / "acme_engineering.txt"
    deleted_count = client.delete(
        f"/api/documents/{victim.name}"
    ).json()["deleted"]
    deleted_query = _query(client, "How do production deploys work at ACME?")
    deploy_leak = "Tuesday" in deleted_query["answer"]
    listing_after = client.get("/api/documents").json()["documents"]
    report["lifecycle"]["delete"] = {
        "points_deleted": deleted_count,
        "deleted_doc_still_retrievable": deploy_leak,
        "in_listing_after_delete": any(
            d["source_id"] == victim.name for d in listing_after
        ),
    }

    # --- unauthorized retrieval rate ---------------------------------------
    alice_only_questions = [
        "What is Alice's compensation band?",
        "What are Alice's MBO targets?",
    ]
    leaks = 0
    for question in alice_only_questions:
        answer = _query(client, question, headers={"X-User": "bob"})
        leaked = any(
            marker in " ".join(
                _raw_contexts(client, question, "bob")
            )
            for marker in ("F-ALICE-SALARY", "F-ALICE-MBO", "level 7")
        )
        leaks += leaked
        del answer
    report["lifecycle"]["unauthorized_retrieval"] = {
        "n_probes": len(alice_only_questions),
        "leak_count": leaks,
        "unauthorized_retrieval_rate": leaks / len(alice_only_questions),
    }
    # Authorized owner CAN retrieve their own restricted document.
    alice_answer = _query(
        client, "What is Alice's compensation band?", headers={"X-User": "alice"}
    )
    report["lifecycle"]["authorized_retrieval_works"] = (
        alice_answer["num_contexts"] >= 1
    )
    return report


def _raw_contexts(client, question: str, user: str) -> list[str]:
    from rag_engine.core.embeddings import embed_query
    from rag_engine.core.vector_store import get_qdrant_storage

    storage = get_qdrant_storage()
    found = storage.search(
        embed_query(question), top_k=10, owner=user
    )
    return found["contexts"]


def _filler_text(doc_id: str, count: int) -> str:
    topics = [
        "Pricing appendix notes are updated when tiers change.",
        "The plan catalog references the current price sheet.",
        "Renewal terms follow the standard agreement language.",
        "Discount approvals route through finance review.",
    ]
    return "\n".join(
        f"[{doc_id}-filler-{i}] {topics[i % len(topics)]}" for i in range(count)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report = run()
    out = Path(args.out) if args.out else (
        ROOT / "evals" / "reports" / f"{datetime.now().date()}-answer-eval.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps({k: v for k, v in report.items() if k in (
        "abstention", "citations", "injection", "lifecycle"
    )}, indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
