from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest

from recognar.core.types import Frame
from recognar.sources.realtime import LatestFrameSource


class Fake:
    def __init__(self, n: int, fps: float | None = None, fail_at: int | None = None) -> None:
        self.n, self.fps, self.fail_at, self.closed = n, fps, fail_at, False

    def frames(self) -> Iterator[Frame]:
        for i in range(self.n):
            if i == self.fail_at:
                raise OSError("camera unplugged")
            if self.fps:
                time.sleep(1 / self.fps)
            yield Frame(np.zeros((2, 2, 3), np.uint8), i * 0.05)

    def close(self) -> None:
        self.closed = True


def test_slow_consumer_gets_latest_frames_and_drops_others() -> None:
    src = Fake(40, fps=400)
    live = LatestFrameSource(src)
    got = []
    for f in live.frames():
        got.append(f.timestamp)
        time.sleep(0.01)  # 4x slower than the camera
    live.close()
    assert got == sorted(got) and got[-1] == pytest.approx(39 * 0.05)
    assert live.read == 40 and live.dropped == 40 - len(got) and live.dropped > 10
    assert src.closed


def test_fast_consumer_drops_nothing() -> None:
    live = LatestFrameSource(Fake(20, fps=200))
    assert len(list(live.frames())) == 20 and live.dropped == 0
    live.close()


def test_pace_replays_at_timestamp_speed() -> None:
    start = time.monotonic()
    live = LatestFrameSource(Fake(5), pace=True)  # 0.05 s apart -> ~0.2 s
    assert len(list(live.frames())) == 5
    assert time.monotonic() - start >= 0.18
    live.close()


def test_errors_reach_the_consumer() -> None:
    live = LatestFrameSource(Fake(10, fail_at=3))
    with pytest.raises(OSError, match="unplugged"):
        for _ in live.frames():
            time.sleep(0.001)
    live.close()


def test_close_stops_the_reader() -> None:
    live = LatestFrameSource(Fake(10_000, fps=1000))
    next(iter(live.frames()))
    live.close()
    assert not any(t.name == "recognar-frames" and t.is_alive() for t in threading.enumerate())
