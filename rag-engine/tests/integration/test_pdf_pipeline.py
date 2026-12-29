"""Real PDF end-to-end: the product's primary input format.

Everything else in the suite uses text documents; this file proves the
PDF path (magic bytes, per-page parsing, page provenance) against a
generated real PDF.
"""

from __future__ import annotations

import io

import pytest

pytest.importorskip("reportlab")


def make_pdf(pages: list[str]) -> bytes:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    for text in pages:
        y = 750
        for line in text.splitlines():
            pdf.drawString(72, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture()
def two_page_pdf(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir(exist_ok=True)
    doc = uploads / "handbook.pdf"
    doc.write_bytes(
        make_pdf(
            [
                "The quarterly budget is 42 million dollars.",
                "The support email is support@example.com.",
            ]
        )
    )
    return doc


def test_pdf_pages_carry_provenance(two_page_pdf):
    from rag_engine.core.document_loader import load_document_chunks

    chunks = load_document_chunks(two_page_pdf)
    assert chunks
    pages = {c.page for c in chunks}
    assert pages <= {1, 2} and pages  # page numbers recorded


def test_pdf_lifecycle_roundtrip(two_page_pdf):
    from rag_engine.core.documents import DocumentService

    service = DocumentService()
    outcome = service.ingest_document(str(two_page_pdf))
    assert outcome.ingested >= 2  # both pages indexed
    duplicate = service.ingest_document(str(two_page_pdf))
    assert duplicate.duplicate is True

    from rag_engine.core.embeddings import embed_query

    results = service.storage.search(embed_query("quarterly budget"), top_k=10)
    assert any("42 million" in c for c in results["contexts"])

    assert service.delete_document(two_page_pdf.name) >= 1
    after = service.storage.search(embed_query("quarterly budget"), top_k=10)
    assert after["contexts"] == []


def test_pdf_api_roundtrip(two_page_pdf):
    from fastapi.testclient import TestClient

    from rag_engine.api.app import create_app

    client = TestClient(create_app())
    r = client.post(
        "/api/v1/documents/ingest", json={"pdf_path": str(two_page_pdf)}
    )
    assert r.status_code == 200, r.text
    assert r.json()["ingested"] >= 2

    q = client.post(
        "/api/v1/query",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    )
    assert q.status_code == 200
    assert "42" in q.json()["answer"]


def test_fake_pdf_rejected_by_upload_validation(tmp_path):
    from rag_engine.security.uploads import UploadValidationError, save_upload

    with pytest.raises(UploadValidationError, match="not a PDF"):
        save_upload(b"plain text with pdf extension" + b" " * 64, "fake.pdf", tmp_path)
