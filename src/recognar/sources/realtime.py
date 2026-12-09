"""Real-time frame delivery: always process the newest frame, drop the ones in between.

A live camera produces frames at its own rate. If processing is slower, a plain loop
falls further and further behind (the driver buffers frames, latency grows without
bound). :class:`LatestFrameSource` reads the wrapped source on a background thread and
hands the consumer only the most recent frame, counting the ones it skipped. Identity
decisions are per track and robust to gaps, so dropping frames costs little accuracy
and keeps the robot's view current.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from recognar.core.interfaces import FrameSource
from recognar.core.types import Frame


class LatestFrameSource:
    """Wrap ``source``; ``frames()`` yields the newest frame not yet delivered.

    ``pace=True`` replays a recorded source at the speed of its timestamps (a video file
    is otherwise decoded as fast as possible), so a recording behaves like the live
    camera it came from: use it to check what a robot would keep up with.
    """

    def __init__(self, source: FrameSource, *, pace: bool = False) -> None:
        self._source = source
        self._pace = pace
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._done = False
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self.read = 0
        """Frames read from the wrapped source."""
        self.dropped = 0
        """Frames replaced by a newer one before they were consumed."""
        self._thread = threading.Thread(target=self._reader, name="recognar-frames", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        start: tuple[float, float] | None = None  # (wall clock, frame timestamp)
        try:
            for frame in self._source.frames():
                if self._stop.is_set():
                    break
                if self._pace:
                    now = time.monotonic()
                    if start is None:
                        start = (now, frame.timestamp)
                    wait = start[0] + (frame.timestamp - start[1]) - now
                    if wait > 0 and self._stop.wait(wait):
                        break
                with self._cond:
                    if self._latest is not None:
                        self.dropped += 1
                    self._latest = frame
                    self.read += 1
                    self._cond.notify()
        except BaseException as exc:
            self._error = exc
        finally:
            with self._cond:
                self._done = True
                self._cond.notify()

    def frames(self) -> Iterator[Frame]:
        while True:
            with self._cond:
                while self._latest is None and not self._done:
                    self._cond.wait()
                frame, self._latest = self._latest, None
                if frame is None:  # finished and nothing pending
                    if self._error is not None:
                        raise self._error
                    return
            yield frame

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._source.close()
