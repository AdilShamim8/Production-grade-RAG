"""Observability: redaction, structured logs, metrics; and rate limiting."""

from __future__ import annotations

import logging
import time

from rag_engine.observability.logging import (
    RedactingFilter,
    StructuredFormatter,
    configure_logging,
    redact,
    set_request_id,
    get_request_id,
)
from rag_engine.observability.metrics import MetricsRegistry
from rag_engine.security.rate_limit import (
    RateLimitExceeded,
    SlidingWindowLimiter,
    limiter_from_env,
)


# --- redaction -----------------------------------------------------------


def test_redact_masks_openai_keys():
    assert redact("key=sk-abcdef1234567890abcdef") == "key=sk-***REDACTED***"


def test_redact_masks_github_tokens():
    masked = redact("token ghp_" + "a" * 30)
    assert "a" * 30 not in masked
    assert "***REDACTED***" in masked


def test_redact_masks_authorization_headers():
    masked = redact("authorization: Bearer abcdef123456789")
    assert "abcdef123456789" not in masked


def test_redact_recurses_dicts_and_lists():
    payload = {"api_key": "sk-" + "b" * 20, "nested": ["gho_" + "c" * 30]}
    masked = redact(payload)
    assert "***REDACTED***" in masked["api_key"]
    assert "***REDACTED***" in masked["nested"][0]


def test_redact_leaves_ordinary_text_alone():
    assert redact("the quarterly budget is 42 million") == (
        "the quarterly budget is 42 million"
    )


# --- structured logging --------------------------------------------------


def test_structured_formatter_emits_json_with_request_id():
    record = logging.LogRecord(
        name="rag.test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="hello %s", args=("world",), exc_info=None,
    )
    set_request_id("req-123")
    try:
        line = StructuredFormatter().format(record)
    finally:
        set_request_id(None)
    import json

    payload = json.loads(line)
    assert payload["message"] == "hello world"
    assert payload["request_id"] == "req-123"
    assert payload["level"] == "INFO"


def test_redacting_filter_masks_record_messages():
    record = logging.LogRecord(
        name="x", level=logging.ERROR, pathname=__file__,
        lineno=1, msg="failed with key sk-" + "d" * 20, args=None,
        exc_info=None,
    )
    assert RedactingFilter().filter(record) is True
    assert "***REDACTED***" in record.msg


def test_configure_logging_idempotent():
    first = configure_logging()
    second = configure_logging()
    assert first is second


# --- metrics -------------------------------------------------------------


def test_metrics_timed_and_snapshot():
    registry = MetricsRegistry()
    with registry.timed("retrieval"):
        time.sleep(0.001)
    with registry.timed("retrieval"):
        time.sleep(0.001)
    snap = registry.snapshot()
    assert snap["timers"]["retrieval"]["count"] == 2
    assert snap["counters"]["retrieval_calls"] == 2
    assert snap["timers"]["retrieval"]["avg_ms"] > 0


def test_histogram_buckets():
    h = MetricsRegistry().histogram("embed")
    h.observe(5)
    h.observe(49)
    h.observe(5000)
    assert h.buckets["0-10ms"] == 1
    assert h.buckets["10-50ms"] == 1  # boundary rounds up
    assert h.buckets["1000ms+"] == 1
    assert h.avg_ms > 0


# --- rate limiting -------------------------------------------------------


def test_rate_limiter_allows_burst_then_blocks():
    limiter = SlidingWindowLimiter(max_requests=3, window_s=0.2)
    assert limiter.allow("ip1")
    assert limiter.allow("ip1")
    assert limiter.allow("ip1")
    assert not limiter.allow("ip1")
    # Other keys unaffected (per-key isolation).
    assert limiter.allow("ip2")


def test_rate_limiter_window_reopens():
    limiter = SlidingWindowLimiter(max_requests=1, window_s=0.05)
    assert limiter.allow("k")
    assert not limiter.allow("k")
    time.sleep(0.08)
    assert limiter.allow("k")


def test_rate_limiter_reports_retry_after():
    limiter = SlidingWindowLimiter(max_requests=1, window_s=1.0)
    limiter.allow("k")
    retry = limiter.check("k")
    assert retry is not None and 0 < retry <= 1.05


def test_limiter_from_env_disabled():
    assert limiter_from_env(lambda k, d=None: "0") is None
    assert limiter_from_env(lambda k, d=None: "bogus") is None


def test_limiter_from_env_enabled():
    limiter = limiter_from_env(lambda k, d=None: "60")
    assert limiter is not None
    assert limiter.max_requests == 60
