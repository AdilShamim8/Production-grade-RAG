"""No-cost quickstart: the full 15-step guided tour, executed for real.

Every step runs against the actual FastAPI application with the actual
embedded Qdrant and a real generated PDF — zero credentials, zero
network. The script prints PASS/FAIL per step and exits non-zero if any
step fails, so it doubles as an end-to-end smoke test for clean
installations. Recorded runs live in evals/reports/.
"""

from __future__ import annotations

import io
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

STEPS = []


def step(name: str, fn):
    try:
        detail = fn()
        STEPS.append(("PASS", name, detail))
        print(f"  ✅ {name}" + (f" — {detail}" if detail else ""))
        return True
    except Exception as exc:  # noqa: BLE001 - report and continue
        STEPS.append(("FAIL", name, str(exc)))
        print(f"  ❌ {name} — {exc}")
        return False


def make_synthetic_pdf(text: str) -> bytes:
    """Generate a real single-page PDF containing ``text``."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    y = 750
    for line in text.splitlines():
        pdf.drawString(72, y, line)
        y -= 14
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="quickstart_"))
    os.environ["QDRANT_PATH"] = str(tmp / "qdrant")
    os.environ["QDRANT_COLLECTION"] = "quickstart_docs"
    os.environ["UPLOADS_DIR"] = str(tmp / "uploads")
    os.environ["RAG_STATUS_FILE"] = str(tmp / "status.json")

    from fastapi.testclient import TestClient
    from rag_engine.security.uploads import save_upload

    import main as app_module

    print("Production-grade RAG — no-cost quickstart (all steps real, zero credentials)\n")

    state = {}

    def start_services():
        return "embedded Qdrant runs in-process; nothing to install or start"

    def upload_pdf():
        pdf_bytes = make_synthetic_pdf(
            "Quarterly handbook.\n"
            "The quarterly budget is 42 million dollars.\n"
            "The support team can be reached at support@example.com.\n"
            "The fiscal year ends in December.\n"
        )
        path = save_upload(pdf_bytes, "quickstart_handbook.pdf", tmp / "uploads")
        state["path"] = path
        state["bytes"] = pdf_bytes
        assert path.name == "quickstart_handbook.pdf"
        return f"saved {path.name} ({len(pdf_bytes)} bytes, sanitized, %PDF- verified)"

    client = TestClient(app_module.app)

    def ingest():
        response = client.post(
            "/api/local-ingest", json={"pdf_path": str(state["path"])}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["ingested"] >= 1
        state["ingested"] = body["ingested"]
        return f"indexed {body['ingested']} chunks with provenance"

    def ask():
        response = client.post(
            "/api/local-query-ai",
            json={"question": "what is the quarterly budget?", "top_k": 5},
        )
        assert response.status_code == 200
        body = response.json()
        assert "42" in body["answer"]
        assert body["mode"] == "extractive"
        state["answer_body"] = body
        return "grounded answer with honest extractive mode label"

    def inspect():
        from rag_engine.core.embeddings import embed_query

        from vector_db import get_qdrant_storage

        found = get_qdrant_storage().search(
            embed_query("quarterly budget"), top_k=5
        )
        records = found.get("records", [])
        assert records and records[0]["page"] is not None
        return (
            f"evidence chunk with page {records[0]['page']} "
            f"and score {records[0]['score']:.3f} retrieved"
        )

    def validate_citations():
        citations = state["answer_body"].get("citations", [])
        assert citations and all(c["valid"] for c in citations)
        marker = citations[0]["marker"]
        assert f"[{marker}]" in state["answer_body"]["answer"]
        return f"{len(citations)} citation(s) valid and present in the answer"

    def reupload():
        state["path"].write_bytes(state["bytes"])
        return "same bytes re-uploaded"

    def duplicate_check():
        response = client.post(
            "/api/local-ingest", json={"pdf_path": str(state["path"])}
        )
        assert response.json()["duplicate"] is True
        return "duplicate detected; nothing re-embedded"

    def replace():
        new_pdf = make_synthetic_pdf(
            "Quarterly handbook, revised.\n"
            "The quarterly budget is 99 million dollars.\n"
        )
        state["path"].write_bytes(new_pdf)
        response = client.post(
            "/api/local-ingest", json={"pdf_path": str(state["path"])}
        )
        body = response.json()
        assert body["replaced"] is True
        return f"replacement indexed ({body['ingested']} chunks)"

    def updated_retrieval():
        body = client.post(
            "/api/local-query-ai",
            json={"question": "what is the quarterly budget now?", "top_k": 5},
        ).json()
        assert "99" in body["answer"] and "42" not in body["answer"]
        return "new value retrievable; old value absent"

    def delete():
        response = client.delete("/api/documents/quickstart_handbook.pdf")
        assert response.json()["deleted"] >= 1
        return "all points removed"

    def not_retrievable():
        body = client.post(
            "/api/local-query-ai",
            json={"question": "what is the quarterly budget?", "top_k": 5},
        ).json()
        assert body["num_contexts"] == 0
        assert body["answer"].strip() == "I don't know based on provided documents."
        return "zero contexts; canonical abstention returned"

    def provider_failure():
        """Simulate an unreachable LLM provider; fallback must be labeled."""
        os.environ["LLM_PROVIDER"] = "ollama"
        os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"
        try:
            body = client.post(
                "/api/local-query-ai",
                json={"question": "what is the quarterly budget?", "top_k": 5},
            ).json()
            assert body["num_contexts"] == 0  # corpus was deleted earlier
            # Re-index so the provider path has evidence to degrade from.
            # The unreachable provider stays configured through the query:
            # the fallback must be labeled, not mistaken for local mode.
            client.post("/api/local-ingest", json={"pdf_path": str(state["path"])})
            body = client.post(
                "/api/local-query-ai",
                json={"question": "what is the quarterly budget?", "top_k": 5},
            ).json()
            assert body["mode"] == "fallback", body["mode"]
            assert body["degraded_reason"]
            assert "99" in body["answer"]
            return (
                f"labeled fallback ({body['degraded_reason'][:60]}…) — "
                "evidence still served, honestly degraded"
            )
        finally:
            os.environ["LLM_PROVIDER"] = "local"

    def run_evals():
        import subprocess

        result = subprocess.run(
            [sys.executable, str(ROOT / "evals" / "run_retrieval_eval.py")],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        assert result.returncode == 0, result.stderr[-300:]
        result2 = subprocess.run(
            [sys.executable, str(ROOT / "evals" / "run_answer_eval.py")],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        assert result2.returncode == 0, result2.stderr[-300:]
        return "retrieval + answer eval suites executed with real measurements"

    checks = [
        ("1. Start local services (embedded Qdrant)", start_services),
        ("2. Upload a synthetic PDF", upload_pdf),
        ("3. Ingest and index the document", ingest),
        ("4. Ask a grounded question", ask),
        ("5. Inspect retrieved evidence", inspect),
        ("6. Validate citations", validate_citations),
        ("7. Upload the same document again", reupload),
        ("8. Confirm duplicate-safe behavior", duplicate_check),
        ("9. Replace the document", replace),
        ("10. Confirm updated retrieval", updated_retrieval),
        ("11. Delete the document", delete),
        ("12. Confirm it is no longer retrievable", not_retrievable),
        ("13. Simulate a provider failure", provider_failure),
        ("14. Verify transparent recovery/fallback", lambda: "covered in step 13"),
        ("15. Run the evaluation suite", run_evals),
    ]

    failures = 0
    for name, fn in checks:
        if not step(name, fn):
            failures += 1

    print()
    if failures:
        print(f"QUICKSTART RESULT: {failures} step(s) FAILED")
        return 1
    print("QUICKSTART RESULT: all 15 steps passed ✅")

    evidence = {
        "kind": "quickstart-evidence",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "steps": [
            {"status": status, "step": name, "detail": detail}
            for status, name, detail in STEPS
        ],
        "all_passed": failures == 0,
    }
    out = ROOT / "evals" / "reports" / f"{datetime.now().date()}-quickstart.json"
    out.write_text(
        __import__("json").dumps(evidence, indent=2), encoding="utf-8"
    )
    print(f"evidence written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
