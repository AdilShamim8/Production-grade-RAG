"""In-process per-IP sliding-window rate limiter.

Protects the local API from accidental floods and casual abuse. Scope is
one process — a distributed deployment needs an external limiter; stated
in the threat model rather than silently assumed.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_s: float):
        self.retry_after_s = retry_after_s
        super().__init__(
            f"rate limit exceeded; retry after {retry_after_s:.1f}s"
        )


class SlidingWindowLimiter:
    def __init__(self, max_requests: int, window_s: float):
        self.max_requests = max_requests
        self.window_s = window_s
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> None:
        hits = self._hits[key]
        while hits and now - hits[0] > self.window_s:
            hits.popleft()
        if not hits and key in self._hits and not self._hits[key]:
            del self._hits[key]

    def check(self, key: str) -> float | None:
        """Allow the request, or return the seconds until it would fit."""
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            hits = self._hits[key]
            if len(hits) < self.max_requests:
                hits.append(now)
                return None
            retry_after = self.window_s - (now - hits[0]) + 0.01
            return max(retry_after, 0.01)

    def allow(self, key: str) -> bool:
        return self.check(key) is None


def limiter_from_env(env_getter=None) -> SlidingWindowLimiter | None:
    """Build the limiter from RAG_RATE_LIMIT_RPM; None disables it."""
    import os

    getter = env_getter or os.getenv
    raw = getter("RAG_RATE_LIMIT_RPM", "120")
    try:
        rpm = int(raw)
    except (TypeError, ValueError):
        return None
    if rpm <= 0:
        return None
    return SlidingWindowLimiter(max_requests=rpm, window_s=60.0)
