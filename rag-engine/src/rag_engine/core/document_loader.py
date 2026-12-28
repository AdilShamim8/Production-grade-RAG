"""Document loading and chunking with page-level provenance.

Ports the root application's parsing pipeline (llama-index ``PDFReader`` +
``SentenceSplitter``, 1000/200 defaults, OCR-space normalization) into the
engine and extends it with the provenance the root app dropped: every
chunk remembers which page it came from, so citations can reference
pages (gap G-014).

Supported inputs: ``.pdf`` (page-aware), ``.txt``/``.md`` (single page).
Text files matter for evaluation datasets; PDFs remain the product path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field as dc_field
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from rag_engine.config import get_settings

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded or parsed."""


@dataclass
class Chunk:
    """A retrievable text unit with provenance."""

    text: str
    page: int | None = None
    index: int = 0
    source: str | None = dc_field(default=None)


_SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b")


def normalize_pdf_text(text: str) -> str:
    """Normalize OCR artifacts: spaced letters, nbsp/BOM, runs of spaces."""
    if not text:
        return ""
    cleaned = text.replace("\u00a0", " ").replace("\ufeff", " ")
    cleaned = _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _validate_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise DocumentLoadError(f"File not found: {p}")
    if not p.is_file():
        raise DocumentLoadError(f"Not a file: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported format: {p.suffix.lower()}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return p


def _enforce_size(p: Path) -> None:
    settings = get_settings()
    max_bytes = int(settings.max_upload_size_mb * 1024 * 1024)
    size = p.stat().st_size
    if size > max_bytes:
        raise DocumentLoadError(
            f"File too large: {size / 1024 / 1024:.1f}MB "
            f"(max {settings.max_upload_size_mb:.0f}MB)"
        )


def _split_pages(p: Path) -> list[tuple[str, int | None]]:
    """Return [(page_text, page_number_or_None), ...] for the document."""
    ext = p.suffix.lower()
    if ext == ".pdf":
        docs = PDFReader().load_data(file=str(p))
        pages: list[tuple[str, int | None]] = []
        for i, doc in enumerate(docs, start=1):
            text = getattr(doc, "text", None) or ""
            if not text or not text.strip():
                continue
            page_label = (doc.metadata or {}).get("page_label")
            try:
                page_num = int(page_label) if page_label is not None else i
            except (TypeError, ValueError):
                page_num = i
            pages.append((normalize_pdf_text(text), page_num))
        if not pages:
            raise DocumentLoadError(f"No extractable text in {p.name} (scanned PDF?)")
        return pages
    # Plain-text formats: one logical "page".
    text = p.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise DocumentLoadError(f"No content extracted from {p.name}")
    return [(text.strip(), 1)]


def _make_splitter() -> SentenceSplitter:
    settings = get_settings()
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def _fallback_window_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-window splitting used when the sentence splitter is unusable."""
    step = max(chunk_size - overlap, 1)
    if len(text) <= chunk_size:
        return [text]
    return [
        text[i : i + chunk_size]
        for i in range(0, max(len(text) - chunk_size + 1, 1), step)
    ]


def _safe_split(splitter: SentenceSplitter, page_text: str) -> list[str]:
    """Split with graceful degradation when nltk data is unavailable.

    llama-index's SentenceSplitter needs NLTK corpora on first use; in
    minimal environments (CI runners, slim containers) that data may be
    absent. Degrade to fixed-window chunking instead of failing the
    entire ingestion — logged loudly, never silent.
    """
    try:
        return splitter.split_text(page_text)
    except LookupError as exc:
        import logging

        logging.getLogger(__name__).warning(
            "SentenceSplitter unavailable (%s); falling back to "
            "fixed-window chunking",
            exc,
        )
        from rag_engine.config import get_settings

        settings = get_settings()
        return _fallback_window_split(
            page_text, settings.chunk_size, settings.chunk_overlap
        )


def load_document_chunks(path: str | Path) -> list[Chunk]:
    """Load a document and split it into provenance-carrying chunks."""
    p = _validate_path(path)
    _enforce_size(p)
    splitter = _make_splitter()
    chunks: list[Chunk] = []
    for page_text, page_num in _split_pages(p):
        for piece in _safe_split(splitter, page_text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(text=piece, page=page_num, index=len(chunks), source=p.name)
            )
    if not chunks:
        raise DocumentLoadError(f"No chunks produced from {p.name}")
    return chunks


def load_and_chunk_pdf(path: str) -> list[str]:
    """Backwards-compatible contract from the root app: texts only."""
    return [c.text for c in load_document_chunks(path)]


def compute_hash(content: bytes) -> str:
    """SHA-256 over raw bytes — content addressing for deduplication."""
    import hashlib

    return hashlib.sha256(content).hexdigest()
