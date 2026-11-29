"""Lifecycle of semi-static landmarks (``ACTIVE -> NOT_SEEN -> GONE``).

Rules (per ``ClassPolicy.effective_lifecycle()``; static classes have no lifecycle):

* A landmark that is *in view* (``LandmarkMap.in_view(pose, detect_range_m)``) but not
  detected accumulates "unseen in-view time". Time is accumulated between consecutive
  ``update`` calls; steps longer than ``max_step_s`` credit nothing, so being away (out
  of view, robot elsewhere, process stopped) does not count. Once the accumulated time reaches
  ``not_seen_after_s`` the landmark becomes ``NOT_SEEN``.
* A ``NOT_SEEN`` landmark becomes ``GONE`` once it has been ``NOT_SEEN`` for
  ``gone_after_s`` of wall time (robot clock), whether in view or not.
* A detection of a ``NOT_SEEN`` / ``GONE`` landmark makes it ``ACTIVE`` again and resets
  the accumulated time.

``update`` returns ``StateTransition`` records; ``transition_event`` turns one into a
``STATE_CHANGED`` ``IdentityEvent`` the resolver can put in ``ResolverResult.events``.
Occlusion is not modelled: a landmark hidden behind something is treated as in view.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.config import ClassPolicy, LifecycleConfig
from recognar.core.interfaces import LandmarkMap
from recognar.core.types import (
    CameraIntrinsics,
    Domain,
    EventType,
    IdentityEvent,
    IdentityObservation,
    Landmark,
    LandmarkState,
    Mobility,
    Pose,
)
from recognar.spatial.landmark_map import SqliteLandmarkMap


class LifecycleSettings(BaseModel):
    """Module-local lifecycle tuning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    detect_range_m: float = Field(30.0, gt=0)
    """Landmarks farther than this are not expected to be detected (use
    ``SpatialConfig.max_range_m`` or less)."""

    max_step_s: float = Field(2.0, gt=0)
    """Updates further apart than this are a discontinuity: no time is credited."""


@dataclass(frozen=True, slots=True)
class StateTransition:
    gid: str
    cls: str
    old: LandmarkState
    new: LandmarkState
    timestamp: float
    landmark: Landmark
    """The landmark after the transition."""


def transition_event(
    tr: StateTransition,
    domain: Domain = Domain.OBJECT,
    camera_id: str = "cam0",
) -> IdentityEvent:
    """``STATE_CHANGED`` event for a transition (bbox is all-zero: the landmark may not be
    visible; ``evidence`` carries ``{"from_<old state>": 1.0}``)."""
    lm = tr.landmark
    obs = IdentityObservation(
        gid=lm.gid,
        cls=lm.cls,
        domain=domain,
        mobility=Mobility.SEMI_STATIC,
        bbox_xyxy=np.zeros(4),
        confidence=1.0,
        timestamp=tr.timestamp,
        first_seen=min(lm.first_seen, lm.last_seen),
        last_seen=lm.last_seen,
        camera_id=camera_id,
        label=lm.label,
        world_position=lm.position,
        state=tr.new,
        evidence={f"from_{tr.old.value}": 1.0},
    )
    return IdentityEvent(EventType.STATE_CHANGED, obs, tr.timestamp)


class LandmarkLifecycle:
    """Drives the state of semi-static landmarks of a ``LandmarkMap``."""

    def __init__(
        self,
        landmark_map: LandmarkMap,
        policies: Mapping[str, ClassPolicy],
        settings: LifecycleSettings | None = None,
        default_policy: ClassPolicy | None = None,
    ) -> None:
        self.map = landmark_map
        self.policies = dict(policies)
        self.default_policy = default_policy
        self.settings = settings or LifecycleSettings()
        self._unseen: dict[str, float] = {}
        """Accumulated in-view-but-undetected seconds per gid."""

        self._not_seen_since: dict[str, float] = {}
        self._state: dict[str, LandmarkState] = {}
        """Last state this object saw/set per gid (some maps reset state on upsert)."""

        self._last_t: float | None = None

    def lifecycle_for(self, cls: str) -> LifecycleConfig | None:
        p = self.policies.get(cls, self.default_policy)
        return None if p is None else p.effective_lifecycle()

    def reset(self) -> None:
        self._unseen.clear()
        self._last_t = None

    def update(
        self,
        pose: Pose | None,
        timestamp: float,
        detected: Iterable[str],
        intrinsics: CameraIntrinsics | None = None,
    ) -> list[StateTransition]:
        """Advance the lifecycle by one frame.

        ``detected``: gids of landmarks detected in this frame. ``pose`` None means the
        camera pose is unknown: nothing is considered in view, only timeouts advance.
        """
        dt = 0.0 if self._last_t is None else max(0.0, timestamp - self._last_t)
        if dt > self.settings.max_step_s:
            dt = 0.0  # discontinuity (robot away, process paused): credit nothing
        self._last_t = timestamp
        out: list[StateTransition] = []
        detected_set = set(detected)

        for gid in detected_set:
            lm = self.map.get(gid)
            if lm is None or self.lifecycle_for(lm.cls) is None:
                continue
            self._unseen.pop(gid, None)
            self._not_seen_since.pop(gid, None)
            prev = self._state.get(gid, lm.state)
            if prev is not LandmarkState.ACTIVE or lm.state is not LandmarkState.ACTIVE:
                out.extend(self._transition(lm, prev, LandmarkState.ACTIVE, timestamp))
            self._state[gid] = LandmarkState.ACTIVE

        if pose is not None:
            in_view = self._in_view(pose, intrinsics)
            for lm in in_view:
                life = self.lifecycle_for(lm.cls)
                if life is None or lm.gid in detected_set:
                    continue
                state = self._state.setdefault(lm.gid, lm.state)
                if state is not LandmarkState.ACTIVE:
                    continue
                acc = self._unseen.get(lm.gid, 0.0) + dt
                self._unseen[lm.gid] = acc
                if acc >= life.not_seen_after_s:
                    out.extend(self._transition(lm, state, LandmarkState.NOT_SEEN, timestamp))
                    self._not_seen_since[lm.gid] = timestamp
                    self._unseen.pop(lm.gid, None)

        out.extend(self._check_gone(timestamp))
        return out

    # --- internals ----------------------------------------------------------------------

    def _in_view(self, pose: Pose, intrinsics: CameraIntrinsics | None) -> list[Landmark]:
        rng = self.settings.detect_range_m
        if intrinsics is not None and isinstance(self.map, SqliteLandmarkMap):
            return self.map.in_view(pose, rng, intrinsics=intrinsics)
        return self.map.in_view(pose, rng)

    def _check_gone(self, timestamp: float) -> list[StateTransition]:
        self._adopt_persisted_not_seen()
        out: list[StateTransition] = []
        for gid, since in list(self._not_seen_since.items()):
            lm = self.map.get(gid)
            life = None if lm is None else self.lifecycle_for(lm.cls)
            if lm is None or life is None:
                self._not_seen_since.pop(gid, None)
                continue
            if timestamp - since >= life.gone_after_s:
                out.extend(
                    self._transition(lm, LandmarkState.NOT_SEEN, LandmarkState.GONE, timestamp)
                )
                self._not_seen_since.pop(gid, None)
        return out

    def _adopt_persisted_not_seen(self) -> None:
        """After a restart, resume GONE timeouts of landmarks persisted as NOT_SEEN."""
        if not isinstance(self.map, SqliteLandmarkMap):
            return
        for lm in self.map.landmarks(states=[LandmarkState.NOT_SEEN]):
            if lm.gid not in self._not_seen_since and lm.gid not in self._state:
                since = self.map.state_since(lm.gid)
                self._not_seen_since[lm.gid] = lm.last_seen if since is None else since
                self._state[lm.gid] = LandmarkState.NOT_SEEN

    def _transition(
        self, lm: Landmark, old: LandmarkState, new: LandmarkState, timestamp: float
    ) -> list[StateTransition]:
        self.map.set_state(lm.gid, new, timestamp)
        self._state[lm.gid] = new
        if old is new:
            return []
        after = self.map.get(lm.gid) or lm
        return [StateTransition(lm.gid, lm.cls, old, new, timestamp, after)]
