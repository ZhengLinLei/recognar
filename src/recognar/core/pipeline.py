"""The main loop: frames -> detections -> identities -> events -> sinks.

Every stage is injected through the interfaces in ``core.interfaces``, so the same loop
runs with real components, with fakes in tests, and later with the full resolver (E3).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from recognar.core.config import RecognarConfig
from recognar.core.events import EventEmitter
from recognar.core.interfaces import (
    Detector,
    FrameSource,
    IdentityResolver,
    OutputSink,
    PoseSource,
)
from recognar.core.timing import StageStats, StageTimer
from recognar.core.types import EventType, Frame, IdentityEvent

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineStats:
    frames: int = 0
    detections: int = 0
    observations: int = 0
    events: dict[EventType, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s > 0 else 0.0


class Pipeline:
    def __init__(
        self,
        config: RecognarConfig,
        detector: Detector,
        resolver: IdentityResolver,
        sinks: Sequence[OutputSink],
        pose_source: PoseSource | None = None,
        emitter: EventEmitter | None = None,
    ) -> None:
        if config.needs_pose and pose_source is None:
            log.warning(
                "config has static/semi-static classes but no pose source: "
                "their identities cannot be anchored in the world"
            )
        self.config = config
        self.detector = detector
        self.resolver = resolver
        self.sinks = list(sinks)
        self.pose_source = pose_source
        self.emitter = emitter or EventEmitter(
            lost_after_s=config.resolver.lost_after_s,
            reappear_after_s=config.resolver.reappear_after_s,
        )
        self.stats = PipelineStats()
        self.timer = StageTimer()
        self._last_timestamp: float | None = None

    def step(self, frame: Frame) -> list[IdentityEvent]:
        """Process one frame and publish its events. Returns the events."""
        if self._last_timestamp is not None and frame.timestamp < self._last_timestamp:
            raise ValueError(
                f"frame timestamps must not go backwards "
                f"({frame.timestamp} < {self._last_timestamp})"
            )
        self._last_timestamp = frame.timestamp

        timer = self.timer
        start = time.perf_counter()
        with timer.stage("detect"):
            detections = [
                d for d in self.detector.detect(frame) if self.config.policy_for(d.cls) is not None
            ]
        with timer.stage("pose"):
            pose = self.pose_source.pose_at(frame.timestamp) if self.pose_source else None
        with timer.stage("resolve"):
            result = self.resolver.resolve(frame, pose, detections)
        with timer.stage("emit"):
            events = self.emitter.update(result.observations, frame.timestamp)
            events.extend(result.events)

        self.stats.frames += 1
        self.stats.detections += len(detections)
        self.stats.observations += len(result.observations)
        with timer.stage("publish"):
            self.publish(events)
        timer.add("frame", time.perf_counter() - start)
        return events

    def profile(self) -> dict[str, StageStats]:
        """Latency per stage: pipeline stages (``frame`` = whole step) plus the resolver's
        own (``resolve/...``: embedding per model, gallery queries, spatial) if it keeps a
        ``timer``."""
        out = dict(self.timer.summary())
        inner = getattr(self.resolver, "timer", None)
        if isinstance(inner, StageTimer):
            out.update({f"resolve/{k}": v for k, v in inner.summary().items()})
        return out

    def finish(self, timestamp: float | None = None) -> list[IdentityEvent]:
        """End of a stream: report every still-visible identity as LOST (published and
        returned). ``timestamp`` defaults to the last processed frame's."""
        t = self._last_timestamp if timestamp is None else timestamp
        if t is None:
            return []
        events = self.emitter.finish(t)
        self.publish(events)
        return events

    def reset(self) -> None:
        """Start a new stream: forget detector tracks, resolver short-term state and
        visibility, and allow timestamps to restart. Persistent stores are untouched."""
        self.detector.reset()
        self.resolver.reset()
        self.emitter.reset()
        self._last_timestamp = None

    def run(
        self,
        source: FrameSource,
        on_events: Callable[[list[IdentityEvent]], None] | None = None,
    ) -> PipelineStats:
        """Consume ``source`` until exhausted, then emit LOST for anything still visible."""
        start = time.perf_counter()
        try:
            for frame in source.frames():
                events = self.step(frame)
                if on_events and events:
                    on_events(events)
            final = self.finish()
            if on_events and final:
                on_events(final)
        finally:
            self.stats.elapsed_s += time.perf_counter() - start
            source.close()
        return self.stats

    def close(self) -> None:
        """Close every sink, and the resolver if it holds resources (databases)."""
        for sink in self.sinks:
            sink.close()
        close = getattr(self.resolver, "close", None)
        if callable(close):
            close()

    def publish(self, events: list[IdentityEvent]) -> None:
        """Count and deliver events to every sink."""
        if not events:
            return
        for ev in events:
            self.stats.events[ev.type] = self.stats.events.get(ev.type, 0) + 1
        for sink in self.sinks:
            sink.publish(events)
