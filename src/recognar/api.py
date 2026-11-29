"""High-level client facade.

    from recognar.api import Recognar
    from recognar.core.types import EventType

    with Recognar.from_config("configs/default.yaml") as rec:
        rec.on(EventType.NEW_IDENTITY, lambda ev: print("hello", ev.observation.gid))
        rec.run("0")                       # camera 0, or a video path / stream URL
        # or, frame by frame from your own loop:
        events = rec.process(frame)

``Recognar`` wires the existing building blocks (``Pipeline``, ``EventEmitter``, sinks
from ``config.outputs``) with injectable detector, resolver and pose source, so robot
code only deals with frames in and ``IdentityEvent``s out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from recognar.core.config import RecognarConfig, load_config
from recognar.core.interfaces import (
    Detector,
    FrameSource,
    IdentityResolver,
    OutputSink,
    PoseSource,
)
from recognar.core.pipeline import Pipeline, PipelineStats
from recognar.core.types import EventType, Frame, IdentityEvent
from recognar.outputs.python_api import CallbackSink, EventCallback, QueueSink


def default_detector(config: RecognarConfig) -> Detector:
    """YOLO detector restricted to the configured classes (needs ``recognar[detect]``)."""
    from recognar.detect.yolo import YoloDetector  # noqa: PLC0415  (heavy import)

    classes = None if config.default_policy is not None else list(config.classes)
    return YoloDetector(config.detector, classes=classes)


def default_resolver(config: RecognarConfig) -> IdentityResolver:
    """Current default resolver. Stage E1: track-id passthrough (not persistent)."""
    from recognar.resolver.passthrough import TrackIdResolver  # noqa: PLC0415

    return TrackIdResolver(config)


class Recognar:
    """Frames in, identity events out.

    Args:
        config: validated configuration.
        detector, resolver, pose_source: injected components. ``detector`` defaults to
            YOLO (``default_detector``), ``resolver`` to ``default_resolver``.
        sinks: extra sinks, in addition to those built from ``config.outputs`` when
            ``use_config_outputs`` is True.
    """

    def __init__(
        self,
        config: RecognarConfig,
        *,
        detector: Detector | None = None,
        resolver: IdentityResolver | None = None,
        pose_source: PoseSource | None = None,
        sinks: Sequence[OutputSink] = (),
        use_config_outputs: bool = True,
    ) -> None:
        self.config = config
        self._callbacks = CallbackSink()
        configured: list[OutputSink] = []
        if use_config_outputs:
            from recognar.outputs.registry import build_sinks  # noqa: PLC0415

            configured = build_sinks(config.outputs)
        try:
            self.pipeline = Pipeline(
                config,
                detector if detector is not None else default_detector(config),
                resolver if resolver is not None else default_resolver(config),
                [*configured, *sinks, self._callbacks],
                pose_source=pose_source,
            )
        except BaseException:
            for sink in configured:
                sink.close()
            raise
        self._last_timestamp: float | None = None
        self._closed = False

    @classmethod
    def from_config(
        cls,
        config: str | Path | RecognarConfig,
        *,
        detector: Detector | None = None,
        resolver: IdentityResolver | None = None,
        pose_source: PoseSource | None = None,
        sinks: Sequence[OutputSink] = (),
        use_config_outputs: bool = True,
    ) -> Recognar:
        """Build from a YAML path or an already-loaded ``RecognarConfig``."""
        cfg = config if isinstance(config, RecognarConfig) else load_config(config)
        return cls(
            cfg,
            detector=detector,
            resolver=resolver,
            pose_source=pose_source,
            sinks=sinks,
            use_config_outputs=use_config_outputs,
        )

    # --- consuming events -----------------------------------------------------------

    @property
    def sinks(self) -> list[OutputSink]:
        """Every sink events are delivered to (configured, extra and internal)."""
        return list(self.pipeline.sinks)

    @property
    def stats(self) -> PipelineStats:
        return self.pipeline.stats

    def on(
        self,
        event_type: EventType | str | Sequence[EventType | str] | None,
        callback: EventCallback,
    ) -> EventCallback:
        """Call ``callback(event)`` for events of ``event_type`` (``None`` = all).

        Callback exceptions are logged and do not stop processing.
        """
        return self._callbacks.on(event_type, callback)

    def off(self, callback: EventCallback) -> None:
        self._callbacks.remove(callback)

    def add_sink(self, sink: OutputSink) -> OutputSink:
        self.pipeline.sinks.append(sink)
        return sink

    def queue(self, maxsize: int = 1000) -> QueueSink:
        """Attach and return a new ``QueueSink`` (consume it from another thread)."""
        sink = QueueSink(maxsize=maxsize)
        self.add_sink(sink)
        return sink

    # --- processing ---------------------------------------------------------------

    def process(self, frame: Frame) -> list[IdentityEvent]:
        """Process one frame; events are delivered to every sink and returned."""
        events = self.pipeline.step(frame)
        self._last_timestamp = frame.timestamp
        return events

    def finish(self, timestamp: float | None = None) -> list[IdentityEvent]:
        """End of a ``process`` stream: report every visible identity as LOST."""
        t = self._last_timestamp if timestamp is None else timestamp
        if t is None:
            return []
        events = self.pipeline.emitter.finish(t)
        if events:
            for ev in events:
                self.stats.events[ev.type] = self.stats.events.get(ev.type, 0) + 1
            for sink in self.pipeline.sinks:
                sink.publish(events)
        return events

    def run(
        self,
        source: FrameSource | str | int,
        *,
        camera_id: str = "cam0",
        max_frames: int | None = None,
        on_events: Callable[[list[IdentityEvent]], None] | None = None,
    ) -> PipelineStats:
        """Consume a ``FrameSource`` or open one (video path, camera index, stream URL)
        until it ends; visible identities are reported LOST at the end."""
        if isinstance(source, str | int):
            from recognar.sources.video import open_source  # noqa: PLC0415

            source = open_source(str(source), camera_id=camera_id, max_frames=max_frames)
        return self.pipeline.run(source, on_events=on_events)

    def reset(self) -> None:
        """Forget short-term state (detector tracks, resolver tracks, visibility)."""
        self.pipeline.detector.reset()
        self.pipeline.resolver.reset()
        self.pipeline.emitter.reset()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pipeline.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
