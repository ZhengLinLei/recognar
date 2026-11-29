from __future__ import annotations

import json
import socket
import sys

import numpy as np
import pytest

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink
from recognar.core.types import Domain, EventType, IdentityEvent, IdentityObservation, Mobility
from recognar.outputs.registry import build_sink


def _event(kind: EventType, gid: str = "per-1") -> IdentityEvent:
    o = IdentityObservation(
        gid=gid,
        cls="person",
        domain=Domain.PERSON,
        mobility=Mobility.DYNAMIC,
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        confidence=0.5,
        timestamp=1.0,
        first_seen=1.0,
        last_seen=1.0,
    )
    return IdentityEvent(kind, o, 1.0)


def test_broadcast_to_real_client_and_snapshot() -> None:
    pytest.importorskip("websockets")
    from websockets.sync.client import connect  # noqa: PLC0415

    from recognar.outputs.websocket import WebSocketSink  # noqa: PLC0415

    sink = build_sink(SinkConfig(type="websocket", options={"port": 0}))
    assert isinstance(sink, WebSocketSink)
    assert isinstance(sink, OutputSink)
    assert sink.port > 0
    try:
        sink.publish([_event(EventType.NEW_IDENTITY, "per-1"), _event(EventType.UPDATED, "per-2")])
        sink.publish([_event(EventType.LOST, "per-2")])
        url = f"ws://127.0.0.1:{sink.port}"
        with connect(url, open_timeout=5) as first:
            snapshot = json.loads(first.recv(timeout=5))
            assert snapshot["type"] == "snapshot"
            assert [s["observation"]["gid"] for s in snapshot["identities"]] == ["per-1"]

            with connect(url, open_timeout=5) as second:
                second.recv(timeout=5)  # snapshot
                sink.publish([_event(EventType.REAPPEARED, "per-3")])
                for client in (first, second):
                    msg = json.loads(client.recv(timeout=5))
                    assert msg["type"] == "reappeared"
                    assert msg["observation"]["gid"] == "per-3"
                assert sink.num_clients == 2
    finally:
        sink.close()
    sink.close()  # idempotent
    sink.publish([_event(EventType.UPDATED)])  # ignored after close
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", sink.port)) != 0  # server is gone


def test_port_in_use_raises_oserror() -> None:
    pytest.importorskip("websockets")
    from recognar.outputs.websocket import WebSocketSink  # noqa: PLC0415

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(OSError, match="cannot start"):
            WebSocketSink(port=port)


def test_missing_websockets_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("websockets", "websockets.asyncio", "websockets.asyncio.server"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"recognar\[websocket\]"):
        build_sink(SinkConfig(type="websocket", options={"port": 0}))
