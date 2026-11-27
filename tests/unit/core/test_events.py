from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from recognar.core.events import EventEmitter, event_to_dict
from recognar.core.types import (
    Domain,
    EventType,
    IdentityObservation,
    LandmarkState,
    Mobility,
)


def obs(
    gid: str,
    t: float,
    *,
    is_new: bool = False,
    enrolled: bool = False,
    mobility: Mobility = Mobility.DYNAMIC,
    **extra: Any,
) -> IdentityObservation:
    return IdentityObservation(
        gid=gid,
        cls="person",
        domain=Domain.PERSON,
        mobility=mobility,
        bbox_xyxy=np.array([0.0, 0.0, 10.0, 10.0]),
        confidence=0.9,
        timestamp=t,
        first_seen=0.0,
        last_seen=t,
        is_new=is_new,
        is_enrolled=enrolled,
        **extra,
    )


def types(events: list[Any]) -> list[EventType]:
    return [e.type for e in events]


@pytest.fixture
def emitter() -> EventEmitter:
    return EventEmitter(lost_after_s=2.0, reappear_after_s=10.0)


def test_new_then_updated_then_lost(emitter: EventEmitter) -> None:
    assert types(emitter.update([obs("a", 0.0, is_new=True)], 0.0)) == [
        EventType.NEW_IDENTITY,
        EventType.UNKNOWN_PRESENT,
    ]
    assert types(emitter.update([obs("a", 1.0)], 1.0)) == [EventType.UPDATED]
    assert emitter.update([], 2.5) == []
    lost = emitter.update([], 3.5)
    assert types(lost) == [EventType.LOST]
    assert lost[0].observation.timestamp == 1.0
    assert emitter.visible_gids == set()


def test_short_return_is_update_long_return_is_reappeared(emitter: EventEmitter) -> None:
    emitter.update([obs("a", 0.0, is_new=True)], 0.0)
    emitter.check_lost(5.0)
    # back after 6 s (< reappear_after_s): new visit, but not a "reappearance"
    assert types(emitter.update([obs("a", 6.0)], 6.0)) == [
        EventType.UPDATED,
        EventType.UNKNOWN_PRESENT,
    ]
    emitter.check_lost(9.0)
    assert types(emitter.update([obs("a", 30.0)], 30.0))[0] is EventType.REAPPEARED


def test_known_from_store_is_reappeared(emitter: EventEmitter) -> None:
    assert types(emitter.update([obs("old", 100.0, enrolled=True)], 100.0)) == [
        EventType.REAPPEARED,
        EventType.ENROLLED_MATCH,
    ]


def test_static_identities_never_unknown_present(emitter: EventEmitter) -> None:
    events = emitter.update(
        [obs("lmk", 0.0, is_new=True, mobility=Mobility.STATIC, state=LandmarkState.ACTIVE)],
        0.0,
    )
    assert types(events) == [EventType.NEW_IDENTITY]


def test_finish_loses_everything_visible(emitter: EventEmitter) -> None:
    emitter.update([obs("a", 0.0, is_new=True), obs("b", 0.0, is_new=True)], 0.0)
    assert types(emitter.finish(0.5)) == [EventType.LOST, EventType.LOST]
    assert emitter.finish(1.0) == []


def test_invalid_timeouts() -> None:
    with pytest.raises(ValueError):
        EventEmitter(0.0, 1.0)


def test_event_to_dict_is_json_serialisable(emitter: EventEmitter) -> None:
    (ev, _) = emitter.update(
        [obs("a", 0.0, is_new=True, world_position=np.array([1.0, 2.0, 3.0]))], 0.0
    )
    data = json.loads(json.dumps(event_to_dict(ev)))
    assert data["type"] == "new_identity"
    assert data["observation"]["world_position"] == [1.0, 2.0, 3.0]
    assert data["observation"]["mobility"] == "dynamic"
