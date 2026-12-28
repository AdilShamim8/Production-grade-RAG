"""Upload validation, sanitization, confinement."""

from __future__ import annotations

import pytest

from rag_engine.security.uploads import (
    UploadValidationError,
    resolve_confined_path,
    sanitize_filename,
    save_upload,
    validate_upload_bytes,
)


def test_sanitize_strips_directory_components():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\adil\\evil.pdf") == "evil.pdf"
    assert sanitize_filename("safe_report.pdf") == "safe_report.pdf"


def test_sanitize_replaces_unsafe_characters():
    assert sanitize_filename("my report: 2026?.pdf") == "my_report_2026_.pdf"
    assert sanitize_filename("naïve–report.pdf") != "naïve–report.pdf"


def test_sanitize_handles_windows_reserved_names():
    assert sanitize_filename("CON.pdf").startswith("_")


def test_sanitize_fallback_when_nothing_safe():
    assert sanitize_filename("../..") == "upload"
    assert sanitize_filename("...") == "upload"


def test_sanitize_keeps_length_bounded():
    assert len(sanitize_filename("a" * 500 + ".pdf")) <= 128


def test_validate_rejects_oversize(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0.001")
    with pytest.raises(UploadValidationError, match="too large"):
        validate_upload_bytes(b"x" * 4096, "big.pdf")


def test_validate_rejects_empty():
    with pytest.raises(UploadValidationError, match="Empty"):
        validate_upload_bytes(b"", "empty.pdf")


def test_validate_rejects_fake_pdf():
    with pytest.raises(UploadValidationError, match="not a PDF"):
        validate_upload_bytes(b"plain text pretending" + b" " * 100, "fake.pdf")


def test_validate_accepts_real_pdf_header():
    validate_upload_bytes(b"%PDF-1.7 fake-but-wellformed", "ok.pdf")


def test_save_upload_writes_sanitized_name(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    path = save_upload(b"%PDF-1.7 content", "../../evil.pdf", uploads_dir=tmp_path)
    assert path.parent == tmp_path
    assert path.name == "evil.pdf"


def test_resolve_confined_path_accepts_inside(tmp_path):
    resolved = resolve_confined_path("report.pdf", uploads_dir=tmp_path)
    assert resolved.parent == tmp_path.resolve()
    absolute = str(resolved)
    again = resolve_confined_path(absolute, uploads_dir=tmp_path)
    assert again == resolved


def test_resolve_confined_path_rejects_traversal(tmp_path):
    with pytest.raises(UploadValidationError, match="escapes"):
        resolve_confined_path("../../etc/passwd", uploads_dir=tmp_path)


def test_resolve_confined_path_rejects_outside_absolute(tmp_path):
    with pytest.raises(UploadValidationError, match="escapes"):
        resolve_confined_path("/etc/passwd", uploads_dir=tmp_path)
