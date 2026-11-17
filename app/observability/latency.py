"""In-process percentile tracking for dashboards without PromQL.

Prometheus histograms are the source of truth for alerts; this rolling window
exists so ``/admin/metrics/summary`` can answer "what is p95 right now" for
operators and the demo UI without a metrics backend.

Memory is bounded: a fixed-size ring buffer per key, guarded by a lock.
"""

from __future__ import annotations

import statistics
import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class _Window:
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    errors: int = 0
    count: int = 0

    def snapshot(self) -> dict[str, float | int]:
        values = list(self.samples)
        if not values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "count": self.count, "errors": self.errors}
        values.sort()
        return {
            "p50": round(statistics.quantiles(values, n=100)[49], 4)
            if len(values) > 1
            else round(values[0], 4),
            "p95": round(_quantile(values, 0.95), 4),
            "p99": round(_quantile(values, 0.99), 4),
            "count": self.count,
            "errors": self.errors,
        }


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[index]


class LatencyTracker:
    """Fixed-window latency and error tracking keyed by a small label tuple."""

    def __init__(self, window: int = 512) -> None:
        self._window_size = window
        self._windows: dict[str, _Window] = {}
        self._lock = threading.Lock()

    def observe(self, key: str, latency_ms: float, *, error: bool = False) -> None:
        with self._lock:
            window = self._windows.get(key)
            if window is None:
                window = _Window(samples=deque(maxlen=self._window_size))
                self._windows[key] = window
            window.samples.append(latency_ms)
            window.count += 1
            if error:
                window.errors += 1

    def summary(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return {key: window.snapshot() for key, window in sorted(self._windows.items())}

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()


_latency = LatencyTracker()


def get_latency_tracker() -> LatencyTracker:
    return _latency
