"""Privacy-aware logging: structured records, request IDs, secret redaction.

Never log: full document texts, secrets (API keys, bearer tokens), or
model chain-of-thought. The redaction filter masks common credential
patterns; the structured formatter emits JSON lines parseable by log
shippers. Request IDs come from a contextvar set by middleware so every
log line within a request correlates.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
from typing import Any

_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

# Credential-looking patterns that must never reach a log sink.
_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "sk-***REDACTED***"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "ghp_***REDACTED***"),
    (re.compile(r"gho_[A-Za-z0-9]{20,}"), "gho_***REDACTED***"),
    (re.compile(r"AIza[A-Za-z0-9_-]{20,}"), "AIza***REDACTED***"),
    (re.compile(
        r"(?i)authorization['\"]?\s*[:=]\s*['\"]?bearer\s+\S+"
    ), "Authorization: Bearer ***REDACTED***"),
    (re.compile(
        r"(?i)(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9_\-\.]{16,}"
    ), r"\1***REDACTED***"),
]


def redact(value: Any) -> Any:
    """Recursively mask credential-shaped substrings in strings/dicts."""
    if isinstance(value, str):
        out = value
        for pattern, replacement in _REDACTION_PATTERNS:
            out = pattern.sub(replacement, out)
        return out
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact(v) for v in value)  # type: ignore[call-arg]
    return value


def set_request_id(request_id: str | None) -> None:
    _request_id.set(request_id)


def get_request_id() -> str | None:
    return _request_id.get()


class RedactingFilter(logging.Filter):
    """Filter applied to a handler: masks credentials in emitted messages.

    Args are flattened into the message *before* redaction: a secret
    split across a template and its interpolation parameters
    (``logger.info("key sk-%s", secret)``) must not slip through prefix
    matching on either half alone.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            record.msg = record.getMessage()
            record.args = None
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        return True


class StructuredFormatter(logging.Formatter):
    """JSON-lines formatter with level, logger, request id and timestamp."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = get_request_id()
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(
    level: int | str = logging.INFO, structured: bool = True
) -> logging.Handler:
    """Install the redacting, structured root handler. Idempotent."""
    root = logging.getLogger()
    handler = None
    for existing in root.handlers:
        if getattr(existing, "_rag_engine", False):
            return existing  # already configured
    handler = logging.StreamHandler()
    handler._rag_engine = True  # type: ignore[attr-defined]
    if structured:
        handler.setFormatter(StructuredFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            )
        )
    handler.addFilter(RedactingFilter())
    root.addHandler(handler)
    root.setLevel(level)
    return handler
