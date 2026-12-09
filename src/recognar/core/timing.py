"""Per-stage latency accounting (``recognar bench``, profiling on the robot)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class StageStats:
    calls: int
    total_s: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


class StageTimer:
    """Wall-clock time per named stage. Percentiles use the last ``window`` samples."""

    def __init__(self, window: int = 2000) -> None:
        self._window = window
        self._calls: dict[str, int] = {}
        self._total: dict[str, float] = {}
        self._recent: dict[str, deque[float]] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, seconds: float) -> None:
        self._calls[name] = self._calls.get(name, 0) + 1
        self._total[name] = self._total.get(name, 0.0) + seconds
        self._recent.setdefault(name, deque(maxlen=self._window)).append(seconds)

    def reset(self) -> None:
        self._calls.clear()
        self._total.clear()
        self._recent.clear()

    def summary(self) -> dict[str, StageStats]:
        out: dict[str, StageStats] = {}
        for name, calls in self._calls.items():
            ms = np.asarray(self._recent[name]) * 1000.0
            out[name] = StageStats(
                calls=calls,
                total_s=self._total[name],
                mean_ms=self._total[name] * 1000.0 / calls,
                p50_ms=float(np.percentile(ms, 50)),
                p95_ms=float(np.percentile(ms, 95)),
                max_ms=float(np.max(ms)),
            )
        return out
