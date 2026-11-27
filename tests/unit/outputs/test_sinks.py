from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink
from recognar.core.types import (
    Domain,
    EventType,
    IdentityEvent,
    IdentityObservation,
    Mobility,
)
from recognar.outputs.jsonl import JsonlSink
from recognar.outputs.registry import FilteredSink, build_sink, build_sinks


def _event(kind: EventType) -> IdentityEvent:
    o = IdentityObservation(
        gid="per-1",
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


def test_jsonl_writes_one_event_per_line(tmp_path: Path) -> None:
    path = tmp_path / "out" / "events.jsonl"
    sink = JsonlSink(path)
    assert isinstance(sink, OutputSink)
    sink.publish([_event(EventType.NEW_IDENTITY), _event(EventType.UPDATED)])
    sink.close()
    lines = path.read_text().splitlines()
    assert [json.loads(line)["type"] for line in lines] == ["new_identity", "updated"]


def test_registry_builds_filtered_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    sink = build_sink(SinkConfig(type="jsonl", options={"path": str(path)}, emit=("lost",)))
    assert isinstance(sink, FilteredSink)
    sink.publish([_event(EventType.UPDATED), _event(EventType.LOST)])
    sink.close()
    assert [json.loads(x)["type"] for x in path.read_text().splitlines()] == ["lost"]


def test_registry_errors() -> None:
    with pytest.raises(ValueError, match="unknown output sink 'carrier_pigeon'"):
        build_sinks([SinkConfig(type="carrier_pigeon")])
    with pytest.raises(ValueError, match="jsonl"):
        build_sink(SinkConfig(type="jsonl", options={"path": "-"}, emit=("teleported",)))
