from __future__ import annotations

import numpy as np
import pytest

from fakes import ListFrameSource, ListSink, ScriptedDetector
from recognar.core.config import ClassPolicy, RecognarConfig, ResolverConfig
from recognar.core.interfaces import IdentityResolver
from recognar.core.pipeline import Pipeline
from recognar.core.types import Detection, Domain, EventType, Frame, Mobility
from recognar.resolver.passthrough import TrackIdResolver


def _frame(t: float) -> Frame:
    return Frame(image=np.zeros((48, 64, 3), dtype=np.uint8), timestamp=t)


def _det(cls: str, track: int | None) -> Detection:
    return Detection(bbox_xyxy=np.array([1.0, 1.0, 20.0, 20.0]), cls=cls, score=0.8, track_id=track)


@pytest.fixture
def config() -> RecognarConfig:
    return RecognarConfig(
        classes={"person": ClassPolicy(mobility=Mobility.DYNAMIC, domain=Domain.PERSON)},
        resolver=ResolverConfig(lost_after_s=0.15, reappear_after_s=1.0),
    )


def test_end_to_end_with_fakes(config: RecognarConfig) -> None:
    # person track 1 visible for 3 frames; a cat (no policy) and an untracked person ignored
    script = {
        0.0: [_det("person", 1), _det("cat", 2), _det("person", None)],
        0.1: [_det("person", 1)],
        0.2: [_det("person", 1)],
        0.3: [],
        0.4: [],
    }
    sink = ListSink()
    resolver = TrackIdResolver(config)
    assert isinstance(resolver, IdentityResolver)
    pipeline = Pipeline(config, ScriptedDetector(script, ["person", "cat"]), resolver, [sink])

    stats = pipeline.run(ListFrameSource([_frame(t) for t in sorted(script)]))
    pipeline.close()

    assert [e.type for e in sink.events] == [
        EventType.NEW_IDENTITY,
        EventType.UNKNOWN_PRESENT,
        EventType.UPDATED,
        EventType.UPDATED,
        EventType.LOST,
    ]
    assert {e.observation.gid for e in sink.events} == {"trk-cam0-1"}
    assert sink.closed
    assert stats.frames == 5
    assert stats.detections == 4  # cat dropped before the resolver
    assert stats.observations == 3
    assert stats.events[EventType.UPDATED] == 2


def test_end_of_stream_reports_lost(config: RecognarConfig) -> None:
    sink = ListSink()
    pipeline = Pipeline(
        config,
        ScriptedDetector({0.0: [_det("person", 1)]}, ["person"]),
        TrackIdResolver(config),
        [sink],
    )
    pipeline.run(ListFrameSource([_frame(0.0)]))
    assert sink.events[-1].type is EventType.LOST


def test_rejects_time_going_backwards(config: RecognarConfig) -> None:
    pipeline = Pipeline(config, ScriptedDetector({}, ["person"]), TrackIdResolver(config), [])
    pipeline.step(_frame(1.0))
    with pytest.raises(ValueError, match="backwards"):
        pipeline.step(_frame(0.5))


def test_warns_when_static_classes_have_no_pose(caplog: pytest.LogCaptureFixture) -> None:
    cfg = RecognarConfig(classes={"traffic light": ClassPolicy(mobility=Mobility.STATIC)})
    Pipeline(cfg, ScriptedDetector({}, []), TrackIdResolver(cfg), [])
    assert "no pose source" in caplog.text
