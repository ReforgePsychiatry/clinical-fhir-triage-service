"""Thread-safe in-memory request/latency metrics."""

from __future__ import annotations

import threading
from collections import Counter


class MetricsStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._latencies_ms: list[float] = []

    def record(self, decision: str, latency_ms: float) -> None:
        with self._lock:
            self._counts[decision] += 1
            self._latencies_ms.append(latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            lats = sorted(self._latencies_ms)
            n = len(lats)
            p50 = lats[n // 2] if n else 0.0
            p95 = lats[min(n - 1, int(n * 0.95))] if n else 0.0
            return {
                "total_requests": n,
                "decisions": dict(self._counts),
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
            }
