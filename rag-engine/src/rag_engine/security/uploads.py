"""Upload validation, filename sanitization, and path confinement.

Closes two verified gaps: G-012 (the Streamlit app wrote
``uploads/<file.name>`` with attacker-controlled names — path separators
can escape the uploads directory; no size or magic-byte checks) and
G-029 (the ingest API accepted arbitrary filesystem paths, letting any
caller index host files outside the uploads directory).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from rag_engine.config import get_settings

_DANGEROUS_PATTERNS = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class UploadValidationError(ValueError):
    """Raised when an upload fails validation."""


def sanitize_filename(name: str) -> str:
    """Return a filesystem-safe filename derived from ``name``.

    - strips any directory components (``../etc/passwd`` -> ``passwd``)
    - removes control and unsafe characters
    - NFKC-normalizes unicode lookalikes
    - preserves a recognized extension
    - falls back to ``upload`` when nothing safe remains
    """
    raw = Path(name.replace("\\", "/")).name  # drop all directory parts
    normalized = unicodedata.normalize("NFKC", raw)
    cleaned = _DANGEROUS_PATTERNS.sub("_", normalized).strip("._")
    if not cleaned:
        return "upload"
    stem = cleaned.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED:
        cleaned = f"_{cleaned}"
    if len(cleaned) > 128:
        cleaned = cleaned[:128]
    return cleaned


def validate_upload_bytes(data: bytes, filename: str) -> None:
    """Enforce size and content-type sanity before anything is written."""
    settings = get_settings()
    max_bytes = int(settings.max_upload_size_mb * 1024 * 1024)
    if len(data) > max_bytes:
        raise UploadValidationError(
            f"File too large: {len(data) / 1024 / 1024:.1f}MB "
            f"(max {settings.max_upload_size_mb:.0f}MB)"
        )
    if not data:
        raise UploadValidationError("Empty upload")
    ext = Path(sanitize_filename(filename)).suffix.lower()
    if ext == ".pdf" and not data[:1024].lstrip().startswith(b"%PDF-"):
        raise UploadValidationError(
            "File has .pdf extension but is not a PDF (missing %PDF- header)"
        )


def save_upload(data: bytes, filename: str, uploads_dir: str | Path | None = None) -> Path:
    """Validate then write ``data`` under a sanitized name in uploads_dir."""
    validate_upload_bytes(data, filename)
    base = Path(uploads_dir) if uploads_dir else Path(get_settings().uploads_dir)
    base.mkdir(parents=True, exist_ok=True)
    safe = base / sanitize_filename(filename)
    safe.write_bytes(data)
    return safe


def resolve_confined_path(
    requested: str | Path,
    uploads_dir: str | Path | None = None,
    extra_dirs: list[str | Path] | None = None,
) -> Path:
    """Resolve ``requested`` and refuse anything outside allowed roots.

    Accepts absolute paths that already point inside the uploads
    directory (the deployed flow) and bare filenames (the UI flow).
    ``extra_dirs`` lets a trusted deployment allowlist additional ingest
    roots (``RAG_ALLOWED_INGEST_DIRS``). Rejects traversal attempts and
    absolute paths elsewhere on the host (G-029: the API must not become a
    local-file-inclusion indexer).
    """
    base = (Path(uploads_dir) if uploads_dir else Path(get_settings().uploads_dir)).resolve()
    allowed_roots = [base] + [
        Path(d).resolve() for d in (extra_dirs or []) if str(d).strip()
    ]
    requested_path = Path(requested)
    if requested_path.is_absolute():
        candidate = requested_path.resolve()
    else:
        candidate = (base / requested_path).resolve()
    for root in allowed_roots:
        try:
            candidate.relative_to(root)
            return candidate
        except ValueError:
            continue
    raise UploadValidationError(
        f"Path escapes the allowed ingest directories: {requested}"
    )
