"""In-process latency and call metrics (no external collector required).

Counters and cumulative histograms for retrieval/embedding/generation
latency and error classification. Values are readable via /health-style
snapshots; persistence is not claimed — these are process-lifetime
metrics.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Histogram:
    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    buckets: dict[str, int] = field(default_factory=lambda: {
        "0-10ms": 0, "10-50ms": 0, "50-200ms": 0,
        "200-1000ms": 0, "1000ms+": 0,
    })

    def observe(self, milliseconds: float) -> None:
        self.count += 1
        self.total_ms += milliseconds
        self.max_ms = max(self.max_ms, milliseconds)
        if milliseconds < 10:
            self.buckets["0-10ms"] += 1
        elif milliseconds < 50:
            self.buckets["10-50ms"] += 1
        elif milliseconds < 200:
            self.buckets["50-200ms"] += 1
        elif milliseconds < 1000:
            self.buckets["200-1000ms"] += 1
        else:
            self.buckets["1000ms+"] += 1

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.count if self.count else 0.0


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timers: dict[str, Histogram] = {}
        self._counters: dict[str, int] = {}
        self.started = time.time()

    def histogram(self, name: str) -> Histogram:
        with self._lock:
            if name not in self._timers:
                self._timers[name] = Histogram()
            return self._timers[name]

    def increment(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + delta

    def counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    @contextmanager
    def timed(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000.0
            self.histogram(name).observe(elapsed)
            self.increment(f"{name}_calls")

    def snapshot(self) -> dict:
        with self._lock:
            timers = {
                name: {
                    "count": h.count,
                    "avg_ms": round(h.avg_ms, 2),
                    "max_ms": round(h.max_ms, 2),
                    "p50_bucket": max(
                        h.buckets, key=lambda b: h.buckets[b]
                    )
                    if h.count
                    else None,
                }
                for name, h in self._timers.items()
            }
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "timers": timers,
                "counters": dict(self._counters),
            }


metrics = MetricsRegistry()
