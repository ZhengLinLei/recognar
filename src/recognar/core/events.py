"""Visibility events derived from per-frame identity observations.

The resolver decides *who* each detection is; ``EventEmitter`` decides *what to tell the
client* by tracking when each gid becomes visible, stays visible or disappears:

* ``NEW_IDENTITY``   - first sighting of an observation with ``is_new``.
* ``REAPPEARED``     - a known gid visible again after more than ``reappear_after_s``, or
  first sighting in this run of a gid known from the persistent store.
* ``UPDATED``        - every other observation of a gid (including short returns).
* ``ENROLLED_MATCH`` / ``UNKNOWN_PRESENT`` - once per *visit* (each time a gid becomes
  visible), for enrolled identities and non-enrolled dynamic ones respectively.
* ``LOST``           - a visible gid not observed for more than ``lost_after_s``.

Also hosts ``event_to_dict``, the canonical JSON-friendly serialisation used by every sink.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any

import numpy as np

from recognar.core.types import (
    EventType,
    IdentityEvent,
    IdentityObservation,
    Mobility,
)


@dataclass(slots=True)
class _GidState:
    last: IdentityObservation
    last_seen: float
    visible: bool


class EventEmitter:
    def __init__(self, lost_after_s: float, reappear_after_s: float) -> None:
        if lost_after_s <= 0 or reappear_after_s <= 0:
            raise ValueError("timeouts must be positive")
        self.lost_after_s = lost_after_s
        self.reappear_after_s = reappear_after_s
        self._state: dict[str, _GidState] = {}

    @property
    def visible_gids(self) -> set[str]:
        return {gid for gid, s in self._state.items() if s.visible}

    def update(
        self, observations: list[IdentityObservation], timestamp: float
    ) -> list[IdentityEvent]:
        """Events for the observations of one frame, followed by any LOST events."""
        events: list[IdentityEvent] = []
        for obs in observations:
            state = self._state.get(obs.gid)
            starts_visit = state is None or not state.visible

            if state is None:
                # First sighting in this run: either brand new, or known from the
                # persistent store (a previous run / another day) -> a return.
                kind = EventType.NEW_IDENTITY if obs.is_new else EventType.REAPPEARED
            elif not state.visible and obs.timestamp - state.last_seen > self.reappear_after_s:
                kind = EventType.REAPPEARED
            else:
                kind = EventType.UPDATED
            events.append(IdentityEvent(kind, obs, timestamp))

            if starts_visit:
                if obs.is_enrolled:
                    events.append(IdentityEvent(EventType.ENROLLED_MATCH, obs, timestamp))
                elif obs.mobility is Mobility.DYNAMIC:
                    events.append(IdentityEvent(EventType.UNKNOWN_PRESENT, obs, timestamp))

            self._state[obs.gid] = _GidState(last=obs, last_seen=obs.timestamp, visible=True)

        events.extend(self.check_lost(timestamp))
        return events

    def check_lost(self, timestamp: float) -> list[IdentityEvent]:
        events: list[IdentityEvent] = []
        for state in self._state.values():
            if state.visible and timestamp - state.last_seen > self.lost_after_s:
                state.visible = False
                events.append(IdentityEvent(EventType.LOST, state.last, timestamp))
        return events

    def finish(self, timestamp: float) -> list[IdentityEvent]:
        """End of stream: every still-visible identity is reported LOST."""
        events: list[IdentityEvent] = []
        for state in self._state.values():
            if state.visible:
                state.visible = False
                events.append(IdentityEvent(EventType.LOST, state.last, timestamp))
        return events

    def reset(self) -> None:
        self._state.clear()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


def observation_to_dict(obs: IdentityObservation) -> dict[str, Any]:
    return {f.name: _jsonable(getattr(obs, f.name)) for f in fields(obs)}


def event_to_dict(event: IdentityEvent) -> dict[str, Any]:
    """Stable, JSON-serialisable form of an event (shared by all output sinks)."""
    return {
        "type": event.type.value,
        "timestamp": event.timestamp,
        "observation": observation_to_dict(event.observation),
    }
