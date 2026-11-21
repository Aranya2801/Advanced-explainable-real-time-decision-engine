"""Lightweight latency instrumentation shared by pipeline, API and benchmarks."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


class LatencyRecorder:
    """Thread-safe rolling latency store (milliseconds) keyed by stage name."""

    def __init__(self, maxlen: int = 5000) -> None:
        self._data: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=maxlen))
        self._counts: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def record(self, stage: str, ms: float) -> None:
        with self._lock:
            self._data[stage].append(ms)
            self._counts[stage] += 1

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - start) * 1000.0)

    def summary(self) -> dict[str, dict[str, float]]:
        with self._lock:
            out: dict[str, dict[str, float]] = {}
            for stage, values in self._data.items():
                if not values:
                    continue
                arr = np.fromiter(values, dtype=float)
                out[stage] = {
                    "count": float(self._counts[stage]),
                    "mean_ms": float(arr.mean()),
                    "p50_ms": float(np.percentile(arr, 50)),
                    "p95_ms": float(np.percentile(arr, 95)),
                    "p99_ms": float(np.percentile(arr, 99)),
                    "max_ms": float(arr.max()),
                }
            return out

    def reset(self) -> None:
        with self._lock:
            self._data.clear()
            self._counts.clear()


GLOBAL_LATENCY = LatencyRecorder()
