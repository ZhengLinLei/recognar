from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink
from recognar.core.types import Domain, EventType, IdentityEvent, IdentityObservation, Mobility
from recognar.outputs.mqtt import MqttSink, format_topic
from recognar.outputs.registry import build_sink


def _event(kind: EventType, gid: str = "per-1", camera: str = "front") -> IdentityEvent:
    o = IdentityObservation(
        gid=gid,
        cls="person",
        domain=Domain.PERSON,
        mobility=Mobility.DYNAMIC,
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        confidence=0.5,
        timestamp=2.0,
        first_seen=1.0,
        last_seen=2.0,
        camera_id=camera,
    )
    return IdentityEvent(kind, o, 2.0)


@dataclass
class _Info:
    rc: int = 0


class FakeClient:
    def __init__(self, rc: int = 0) -> None:
        self.rc = rc
        self.published: list[tuple[str, str, int, bool]] = []
        self.calls: list[str] = []

    def connect_async(self, host: str, port: int, keepalive: int) -> None:
        self.calls.append(f"connect {host}:{port}")

    def loop_start(self) -> None:
        self.calls.append("loop_start")

    def loop_stop(self) -> None:
        self.calls.append("loop_stop")

    def disconnect(self) -> None:
        self.calls.append("disconnect")

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> _Info:
        self.published.append((topic, payload, qos, retain))
        return _Info(self.rc)


def test_publishes_events_and_retained_state() -> None:
    client = FakeClient()
    sink = MqttSink(host="broker", port=1884, qos=1, retain=["lost"], client=client)
    assert isinstance(sink, OutputSink)
    assert client.calls == ["connect broker:1884", "loop_start"]

    sink.publish([_event(EventType.NEW_IDENTITY), _event(EventType.LOST)])
    topics = [(t, q, r) for t, _, q, r in client.published]
    assert topics == [
        ("recognar/front/new_identity", 1, False),
        ("recognar/front/identities/per-1", 1, True),
        ("recognar/front/lost", 1, True),
        ("recognar/front/identities/per-1", 1, True),
    ]
    event = json.loads(client.published[0][1])
    assert event["type"] == "new_identity"
    assert event["observation"]["gid"] == "per-1"
    assert event["observation"]["bbox_xyxy"] == [0.0, 0.0, 1.0, 1.0]
    states = [json.loads(p) for t, p, _, _ in client.published if "/identities/" in t]
    assert [s["visible"] for s in states] == [True, False]
    assert states[1]["last_event"] == "lost"

    sink.clear_state(_event(EventType.LOST))
    assert client.published[-1] == ("recognar/front/identities/per-1", "", 1, True)

    sink.close()
    sink.close()
    assert client.calls[-2:] == ["disconnect", "loop_stop"]
    sink.publish([_event(EventType.UPDATED)])
    assert len(client.published) == 5


def test_custom_topic_no_state_and_failures_counted() -> None:
    client = FakeClient(rc=4)  # e.g. MQTT_ERR_NO_CONN
    sink = MqttSink(
        topic="robots/r1/{domain}/{gid}/{type}", state_topic=None, client=client, connect=False
    )
    assert client.calls == []
    sink.publish([_event(EventType.UPDATED, gid="per+#/x")])
    assert [p[0] for p in client.published] == ["robots/r1/person/per___x/updated"]
    assert sink.failed == 1


def test_publish_exception_does_not_propagate() -> None:
    class Broken(FakeClient):
        def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> _Info:
            raise OSError("socket gone")

    sink = MqttSink(client=Broken(), state_topic=None)
    sink.publish([_event(EventType.UPDATED)])
    assert sink.failed == 1


def test_validation() -> None:
    with pytest.raises(ValueError, match="qos"):
        MqttSink(qos=3, client=FakeClient())
    with pytest.raises(ValueError, match="nope"):
        format_topic("x/{nope}", _event(EventType.UPDATED))


def test_registry_builds_real_paho_client() -> None:
    pytest.importorskip("paho.mqtt")
    # connect=False: nothing touches the network.
    sink = build_sink(SinkConfig(type="mqtt", options={"connect": False, "client_id": "t"}))
    assert isinstance(sink, MqttSink)
    sink.publish([_event(EventType.UPDATED)])  # not connected: QoS 0 publish is refused
    assert sink.failed >= 1
    sink.close()


def test_missing_paho_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    blocked: dict[str, Any] = {"paho": None, "paho.mqtt": None, "paho.mqtt.client": None}
    for name in blocked:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"recognar\[mqtt\]"):
        build_sink(SinkConfig(type="mqtt"))
