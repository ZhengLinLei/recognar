from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml

from fakes import ListFrameSource, ListSink, ScriptedDetector, StaticPoseSource
from recognar.api import Recognar
from recognar.core.config import ClassPolicy, RecognarConfig, ResolverConfig, SinkConfig
from recognar.core.types import Detection, Domain, EventType, Frame, IdentityEvent, Mobility
from recognar.outputs.python_api import QueueSink


def _frame(t: float) -> Frame:
    return Frame(image=np.zeros((48, 64, 3), dtype=np.uint8), timestamp=t)


def _det(track: int) -> Detection:
    return Detection(
        bbox_xyxy=np.array([1.0, 1.0, 20.0, 20.0]), cls="person", score=0.8, track_id=track
    )


SCRIPT = {0.0: [_det(1)], 0.1: [_det(1)], 0.2: [_det(1), _det(2)], 0.3: [], 0.4: []}


def _config(**kw: object) -> RecognarConfig:
    return RecognarConfig(
        classes={"person": ClassPolicy(mobility=Mobility.DYNAMIC, domain=Domain.PERSON)},
        # These tests cover the facade, not re-identification: use plain tracker ids.
        resolver=ResolverConfig(lost_after_s=0.15, reappear_after_s=1.0, persistent=False),
        **kw,  # type: ignore[arg-type]
    )


def _detector() -> ScriptedDetector:
    return ScriptedDetector(SCRIPT, ["person"])


def test_run_end_to_end_with_callbacks_and_queue() -> None:
    extra = ListSink()
    rec = Recognar.from_config(
        _config(), detector=_detector(), sinks=[extra], use_config_outputs=False
    )
    new: list[IdentityEvent] = []
    every: list[IdentityEvent] = []
    rec.on(EventType.NEW_IDENTITY, new.append)
    rec.on(None, every.append)
    rec.on("lost", lambda ev: (_ for _ in ()).throw(RuntimeError("bad client")))
    queue = rec.queue()

    with rec:
        stats = rec.run(ListFrameSource([_frame(t) for t in sorted(SCRIPT)]))

    assert [e.observation.gid for e in new] == ["trk-cam0-1", "trk-cam0-2"]
    assert [e.type for e in every] == [e.type for e in extra.events]
    assert [e.type for e in queue.drain()] == [e.type for e in every]
    assert every.count(every[-1]) == 1
    assert {e.observation.gid for e in every if e.type is EventType.LOST} == {
        "trk-cam0-1",
        "trk-cam0-2",
    }
    assert stats.frames == 5
    assert extra.closed
    assert queue.closed


def test_process_frame_by_frame_and_finish() -> None:
    rec = Recognar(_config(), detector=_detector(), use_config_outputs=False)
    assert rec.finish() == []
    events = rec.process(_frame(0.0))
    assert [e.type for e in events] == [EventType.NEW_IDENTITY, EventType.UNKNOWN_PRESENT]
    lost: list[IdentityEvent] = []
    rec.on([EventType.LOST], lost.append)
    final = rec.finish()
    assert [e.type for e in final] == [EventType.LOST]
    assert lost == final
    assert rec.stats.events[EventType.LOST] == 1
    rec.reset()
    rec.close()
    rec.close()


def test_off_unregisters_callback() -> None:
    rec = Recognar(_config(), detector=_detector(), use_config_outputs=False)
    seen: list[IdentityEvent] = []
    cb = rec.on(None, seen.append)
    rec.off(cb)
    rec.process(_frame(0.0))
    assert seen == []


def test_from_yaml_builds_configured_sinks(tmp_path: Path) -> None:
    out = tmp_path / "events.jsonl"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "classes": {"person": {"mobility": "dynamic", "domain": "person"}},
                "resolver": {"persistent": False},
                "outputs": [
                    {"type": "jsonl", "options": {"path": str(out)}},
                    {"type": "python", "options": {"maxsize": 2}},
                ],
            }
        )
    )
    with Recognar.from_config(
        cfg_path, detector=_detector(), pose_source=StaticPoseSource()
    ) as rec:
        queue = next(s for s in rec.sinks if isinstance(s, QueueSink))
        rec.run(ListFrameSource([_frame(t) for t in sorted(SCRIPT)]))
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines[0]["type"] == "new_identity"
    assert len(queue.drain()) == 2
    assert queue.dropped == len(lines) - 2


def test_consumer_thread_sees_events_while_running() -> None:
    rec = Recognar(_config(), detector=_detector(), use_config_outputs=False)
    queue = rec.queue(maxsize=100)
    got: list[EventType] = []
    consumer = threading.Thread(target=lambda: got.extend(e.type for e in queue))
    consumer.start()
    with rec:
        rec.run(ListFrameSource([_frame(t) for t in sorted(SCRIPT)]))
    consumer.join(timeout=5)
    assert got and got[0] is EventType.NEW_IDENTITY


def test_failed_construction_closes_configured_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    import recognar.api as api_mod  # noqa: PLC0415
    from recognar.outputs.registry import register_sink  # noqa: PLC0415

    built: list[ListSink] = []

    def factory() -> ListSink:
        built.append(ListSink())
        return built[-1]

    register_sink("test_api_tracking", factory)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("pipeline failed")

    monkeypatch.setattr(api_mod, "Pipeline", broken)
    with pytest.raises(RuntimeError, match="pipeline failed"):
        Recognar(_config(outputs=(SinkConfig(type="test_api_tracking"),)), detector=_detector())
    assert len(built) == 1
    assert built[0].closed


def test_importing_registry_and_api_stays_light() -> None:
    code = (
        "import sys, recognar.api, recognar.outputs.registry, recognar.outputs.ros2;"
        "heavy = {'paho', 'websockets', 'rclpy', 'recognar_msgs', 'ultralytics', 'cv2'};"
        "print(sorted(heavy & set(sys.modules)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"
