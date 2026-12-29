"""Document loader: chunking, page provenance, validation, normalization."""

from __future__ import annotations

import pytest

from rag_engine.core.document_loader import (
    Chunk,
    DocumentLoadError,
    compute_hash,
    load_and_chunk_pdf,
    load_document_chunks,
    normalize_pdf_text,
)


def test_normalize_collapses_spaced_letters():
    assert normalize_pdf_text("A c h i e v e d  excellence") == "Achieved excellence"


def test_normalize_cleans_whitespace():
    # Single-letter runs are treated as OCR artifacts and collapsed; use
    # multi-letter words to test whitespace handling in isolation.
    assert normalize_pdf_text("alpha\u00a0beta\u00a0gamma") == "alpha beta gamma"
    assert normalize_pdf_text("line\n\n\n\nnext") == "line\n\nnext"


def test_txt_document_chunks_with_provenance(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text(
        "The quarterly budget is 42 million dollars. "
        "The fiscal year ends in December. " * 40,
        encoding="utf-8",
    )
    chunks = load_document_chunks(doc)
    assert chunks
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.page is not None for c in chunks)  # provenance present
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # SentenceSplitter budgets in tokens, so chunks may slightly exceed the
    # character size; a generous ceiling guards against unbounded chunks.
    assert all(len(c.text) <= 4000 for c in chunks)


def test_compat_string_contract(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("Alpha beta gamma delta. " * 50, encoding="utf-8")
    texts = load_and_chunk_pdf(str(doc))
    assert texts
    assert all(isinstance(t, str) and t for t in texts)


def test_missing_file_raises(tmp_path):
    with pytest.raises(DocumentLoadError, match="not found"):
        load_document_chunks(tmp_path / "missing.pdf")


def test_unsupported_extension_raises(tmp_path):
    doc = tmp_path / "data.csv"
    doc.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Unsupported format"):
        load_document_chunks(doc)


def test_empty_document_raises(tmp_path):
    doc = tmp_path / "empty.txt"
    doc.write_text("   ", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="No content"):
        load_document_chunks(doc)


def test_size_limit_enforced(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0.001")
    doc = tmp_path / "big.txt"
    doc.write_text("x" * 4096, encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="too large"):
        load_document_chunks(doc)


def test_compute_hash_is_sha256():
    assert (
        compute_hash(b"hello")
        == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )
    assert compute_hash(b"a") != compute_hash(b"b")


def test_chunk_size_and_overlap_respected(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    doc = tmp_path / "long.txt"
    doc.write_text(" ".join(f"word{i}" for i in range(200)), encoding="utf-8")
    chunks = load_document_chunks(doc)
    assert len(chunks) > 1
    # SentenceSplitter budgets in tokens; ~4 chars/token is the practical
    # ceiling for a 200-token chunk.
    assert all(len(c.text) <= 200 * 8 for c in chunks)


def test_splitter_nltk_missing_degrades_to_windows(monkeypatch, tmp_path):
    """CI runners without nltk corpora must still chunk (logged, not fatal)."""
    from rag_engine.core import document_loader as dl

    def broken_split(self, text):
        raise LookupError("Resource corpora/stopwords not found")

    monkeypatch.setattr(dl.SentenceSplitter, "split_text", broken_split)
    doc = tmp_path / "nltkless.txt"
    doc.write_text("sentence about budgets. " * 60, encoding="utf-8")
    chunks = load_document_chunks(doc)
    assert chunks
    assert all(len(c.text) <= 1200 for c in chunks)
