"""Streamlit UI tests: render smoke + helper contracts (AppTest)."""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("streamlit")

APP_PATH = str(pathlib.Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture()
def app():
    from streamlit.testing.v1 import AppTest

    test = AppTest.from_file(APP_PATH, default_timeout=30)
    test.run()
    return test


def test_app_renders_without_exception(app):
    assert not app.exception


def test_visual_identity_preserved(app):
    # Page title and core sections from the original app remain.
    titles = [el.value for el in app.title]
    assert "Upload a PDF to Ingest" in titles
    assert "Ask a question about your PDFs" in titles


def test_upload_widget_present(app):
    assert any(
        w.label and "Choose a document" in str(w.label)
        for w in app.get("file_uploader")
    )


def test_query_form_present(app):
    forms = app.get("form")
    assert forms, "query form must exist"
    assert any("rag_query_form" in str(f.key) for f in forms)


def test_document_manager_section_renders(app):
    subheaders = [el.value for el in app.subheader]
    assert any("Indexed documents" in str(s) for s in subheaders)


def test_ingestion_jobs_panel_renders(app):
    labels = " ".join(str(getattr(w, "label", "")) for w in app.get("expander"))
    assert "Ingestion jobs" in labels


def test_diagnostics_expander_renders(app):
    labels = " ".join(str(getattr(w, "label", "")) for w in app.get("expander"))
    assert "System diagnostics" in labels


def test_mode_badges_label_degraded_answers():
    """The honesty contract: extractive/fallback never pose as model."""
    import streamlit_app as sa

    captured = []

    class CaptionStub:
        def caption(self, text):
            captured.append(text)

    stub = CaptionStub()
    _orig = sa.st
    sa.st = stub
    try:
        sa._render_mode_badge({"mode": "model"})
        sa._render_mode_badge({"mode": "extractive"})
        sa._render_mode_badge({"mode": "fallback", "degraded_reason": "ollama down"})
    finally:
        sa.st = _orig
    assert any("model" in c and "🟢" in c for c in captured)
    assert any("extractive" in c and "not a model answer" in c for c in captured)
    assert any("fallback" in c and "ollama down" in c for c in captured)


def test_ingest_feedback_duplicate_and_replacement():
    import streamlit_app as sa

    captured = []

    class Stub:
        def success(self, text):
            captured.append(text)

    stub = Stub()
    _orig = sa.st
    sa.st = stub
    try:
        sa._render_ingest_feedback(
            {"duplicate": True, "ingested": 4}, "doc.pdf"
        )
        sa._render_ingest_feedback(
            {"duplicate": False, "ingested": 3, "replaced": True, "stale_deleted": 2},
            "doc.pdf",
        )
    finally:
        sa.st = _orig
    assert any("identical content detected" in c for c in captured)
    assert any("replaced an earlier version" in c and "2 stale" in c for c in captured)


def test_safe_upload_rejects_fake_pdf(tmp_path):
    from rag_engine.security.uploads import UploadValidationError

    with pytest.raises(UploadValidationError):
        from rag_engine.security.uploads import save_upload

        save_upload(b"plain text pretending to be a pdf" + b" " * 64, "fake.pdf", tmp_path)
