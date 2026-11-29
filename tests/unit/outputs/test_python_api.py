from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np
import pytest

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink
from recognar.core.types import Domain, EventType, IdentityEvent, IdentityObservation, Mobility
from recognar.outputs.python_api import CallbackSink, QueueClosed, QueueSink
from recognar.outputs.registry import FilteredSink, build_sink

COLLECTED: list[IdentityEvent] = []


def _event(kind: EventType, gid: str = "per-1", t: float = 1.0) -> IdentityEvent:
    o = IdentityObservation(
        gid=gid,
        cls="person",
        domain=Domain.PERSON,
        mobility=Mobility.DYNAMIC,
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        confidence=0.5,
        timestamp=t,
        first_seen=t,
        last_seen=t,
    )
    return IdentityEvent(kind, o, t)


def collected_by_external_callback(event: IdentityEvent) -> None:
    COLLECTED.append(event)


def test_callback_sink_filters_by_type() -> None:
    every: list[IdentityEvent] = []
    lost: list[IdentityEvent] = []
    sink = CallbackSink(every.append)
    assert isinstance(sink, OutputSink)
    sink.on(EventType.LOST, lost.append)
    sink.on(["new_identity", "lost"], lost.append)
    sink.publish([_event(EventType.NEW_IDENTITY), _event(EventType.LOST)])
    assert [e.type for e in every] == [EventType.NEW_IDENTITY, EventType.LOST]
    assert [e.type for e in lost] == [EventType.NEW_IDENTITY, EventType.LOST, EventType.LOST]


def test_callback_exception_is_logged_and_isolated(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[IdentityEvent] = []

    def boom(event: IdentityEvent) -> None:
        raise RuntimeError("client bug")

    sink = CallbackSink(boom)
    sink.on(None, seen.append)
    with caplog.at_level(logging.ERROR):
        sink.publish([_event(EventType.UPDATED), _event(EventType.UPDATED)])
    assert len(seen) == 2
    assert sink.errors == 2
    assert "client bug" in caplog.text


def test_callback_remove_and_close() -> None:
    seen: list[IdentityEvent] = []
    sink = CallbackSink()
    cb = sink.on(None, seen.append)
    sink.publish([_event(EventType.UPDATED)])
    sink.remove(cb)
    sink.publish([_event(EventType.UPDATED)])
    assert len(seen) == 1
    sink.on(None, seen.append)
    sink.close()
    sink.publish([_event(EventType.UPDATED)])
    assert len(seen) == 1


def test_callback_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="teleported"):
        CallbackSink(print, types=["teleported"])


def test_queue_sink_drop_oldest() -> None:
    q = QueueSink(maxsize=2)
    assert isinstance(q, OutputSink)
    q.publish([_event(EventType.UPDATED, gid=f"per-{i}") for i in range(5)])
    assert q.dropped == 3
    assert len(q) == 2
    assert [e.observation.gid for e in q.drain()] == ["per-3", "per-4"]
    assert q.get_nowait() is None
    with pytest.raises(TimeoutError):
        q.get(timeout=0.01)


def test_queue_sink_cross_thread_iteration() -> None:
    q = QueueSink()
    received: list[str] = []
    consumer = threading.Thread(target=lambda: received.extend(e.observation.gid for e in q))
    consumer.start()
    for i in range(50):
        q.publish([_event(EventType.UPDATED, gid=f"per-{i}")])
    q.close()
    consumer.join(timeout=5)
    assert not consumer.is_alive()
    assert received == [f"per-{i}" for i in range(50)]
    with pytest.raises(QueueClosed):
        q.get(timeout=0.01)
    q.publish([_event(EventType.UPDATED)])  # ignored after close
    assert len(q) == 0


def test_queue_sink_async() -> None:
    q = QueueSink()

    async def main() -> IdentityEvent:
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, q.publish, [_event(EventType.LOST)])
        return await asyncio.wait_for(q.get_async(poll_s=0.01), timeout=5)

    assert asyncio.run(main()).type is EventType.LOST


def test_queue_sink_validates_size() -> None:
    with pytest.raises(ValueError, match="maxsize"):
        QueueSink(maxsize=0)


def test_registry_builds_python_sinks() -> None:
    q = build_sink(SinkConfig(type="python", options={"maxsize": 3}))
    assert isinstance(q, QueueSink)
    assert q.maxsize == 3

    COLLECTED.clear()
    cb = build_sink(
        SinkConfig(
            type="python",
            options={"mode": "callback", "callback": f"{__name__}:collected_by_external_callback"},
            emit=("lost",),
        )
    )
    assert isinstance(cb, FilteredSink)
    cb.publish([_event(EventType.UPDATED), _event(EventType.LOST)])
    assert [e.type for e in COLLECTED] == [EventType.LOST]

    with pytest.raises(ValueError, match="callback"):
        build_sink(SinkConfig(type="python", options={"mode": "callback"}))
    with pytest.raises(ValueError, match="mode"):
        build_sink(SinkConfig(type="python", options={"mode": "carrier_pigeon"}))
    with pytest.raises(ValueError, match=r"package\.module"):
        build_sink(SinkConfig(type="python", options={"mode": "callback", "callback": "nodots"}))
