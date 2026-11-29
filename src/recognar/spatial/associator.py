"""Frame-level association of projected detections to landmarks.

Per frame and per class:

1. **Landmarks** - every detection is gated against nearby landmarks of its class
   (``SqliteLandmarkMap.candidates`` if available, else ``LandmarkMap.associate``) and
   detections are matched to landmarks by optimal assignment (Hungarian), so two
   detections in one frame are never assigned the same landmark. Matched observations are
   fused into the landmark (``upsert``).
2. **Candidates** - unmatched detections are matched (again optimally) to *candidate*
   landmarks held in memory. A candidate becomes a landmark only once it has
   ``ClassPolicy.min_observations`` observations from distinct frames; candidates not
   observed for ``candidate_ttl_s`` are dropped. Single false detections therefore never
   create ghost landmarks.
3. **Promotion** - before creating a landmark, the candidate's fused position is checked
   against existing landmarks of the class within the radius. If one exists and was *not*
   seen in the same frame as the candidate (so they cannot be two distinct objects), the
   candidate's observations are fused into it instead of creating a duplicate.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.config import ClassPolicy
from recognar.core.interfaces import LandmarkMap
from recognar.core.types import Detection, FloatArray, LandmarkMatch, Mobility, Pose
from recognar.spatial.assignment import linear_assignment
from recognar.spatial.geometry import ProjectedPoint
from recognar.spatial.landmark_map import LandmarkMapSettings, SqliteLandmarkMap, gate


class AssociatorSettings(BaseModel):
    """Candidate handling (module-local settings)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_ttl_s: float = Field(10.0, gt=0)
    """Drop a candidate not observed for this long."""

    max_candidates: int = Field(256, gt=0)
    gating: LandmarkMapSettings = Field(default_factory=LandmarkMapSettings)
    """Gate parameters used for candidates (and landmarks if the map does not gate)."""


@dataclass(frozen=True, slots=True)
class SpatialAssignment:
    """Outcome for one detection."""

    index: int
    """Index of the detection in the input list."""

    cls: str
    gid: str | None
    """Landmark gid, or None while the detection only feeds a candidate."""

    is_new: bool
    """The landmark was created by this observation."""

    score: float
    """Spatial match score in [0, 1] (1 for new landmarks)."""

    distance: float
    position: FloatArray
    """Observed world position of this detection."""

    candidate_id: int | None = None
    """Id of the pending candidate when ``gid`` is None."""

    @property
    def pending(self) -> bool:
        return self.gid is None


@dataclass(slots=True)
class _Obs:
    position: FloatArray
    covariance: FloatArray | None
    timestamp: float


@dataclass(slots=True)
class _Candidate:
    cid: int
    cls: str
    position: FloatArray
    covariance: FloatArray | None
    last_seen: float
    observations: list[_Obs] = field(default_factory=list)
    coobserved: set[str] = field(default_factory=set)
    """Landmarks assigned to other detections in a frame where this candidate was seen."""

    def add(self, obs: _Obs, default_sigma: float) -> None:
        self.observations.append(obs)
        self.last_seen = obs.timestamp
        if obs.covariance is None and self.covariance is None:
            n = len(self.observations)
            self.position = self.position + (obs.position - self.position) / n
            return
        default = np.eye(3) * default_sigma**2
        P = self.covariance if self.covariance is not None else default
        R = obs.covariance if obs.covariance is not None else default
        P_inv, R_inv = np.linalg.inv(P), np.linalg.inv(R)
        P_new = np.linalg.inv(P_inv + R_inv)
        self.position = P_new @ (P_inv @ self.position + R_inv @ obs.position)
        self.covariance = 0.5 * (P_new + P_new.T)


class SpatialAssociator:
    """Assigns projected detections to landmarks with delayed landmark creation."""

    def __init__(
        self,
        landmark_map: LandmarkMap,
        policies: Mapping[str, ClassPolicy],
        settings: AssociatorSettings | None = None,
        default_policy: ClassPolicy | None = None,
    ) -> None:
        self.map = landmark_map
        self.policies = dict(policies)
        self.default_policy = default_policy
        self.settings = settings or AssociatorSettings()
        self._candidates: dict[int, _Candidate] = {}
        self._ids = itertools.count(1)

    def policy(self, cls: str) -> ClassPolicy | None:
        p = self.policies.get(cls, self.default_policy)
        if p is None or p.mobility is Mobility.DYNAMIC:
            return None
        return p

    @property
    def num_candidates(self) -> int:
        return len(self._candidates)

    def reset(self) -> None:
        """Forget pending candidates (the landmark map is untouched)."""
        self._candidates.clear()

    def update(
        self,
        detections: Sequence[Detection],
        points: Sequence[ProjectedPoint | None],
        timestamp: float,
        pose: Pose | None = None,
        anchor_pose: Pose | FloatArray | None = None,
    ) -> list[SpatialAssignment | None]:
        """Associate one frame. Returns one entry per detection (None if the detection
        has no projection or its class is not static / semi-static).

        ``pose.anchor`` is stored as the landmarks' anchor; ``anchor_pose`` (the pose of
        that pose-graph node) is registered in the map when it supports it.
        """
        if len(detections) != len(points):
            raise ValueError("detections and points must have the same length")
        anchor = pose.anchor if pose is not None else None
        if (
            anchor is not None
            and anchor_pose is not None
            and isinstance(self.map, SqliteLandmarkMap)
        ):
            self.map.register_anchor(anchor, anchor_pose)
        self._expire(timestamp)

        out: list[SpatialAssignment | None] = [None] * len(detections)
        by_cls: dict[str, list[int]] = {}
        for i, (det, pt) in enumerate(zip(detections, points, strict=True)):
            if pt is not None and self.policy(det.cls) is not None:
                by_cls.setdefault(det.cls, []).append(i)
        for cls, idxs in by_cls.items():
            pts = [p for p in (points[i] for i in idxs) if p is not None]
            for k, res in enumerate(self._update_class(cls, pts, timestamp, anchor)):
                out[idxs[k]] = res if res is None else _with_index(res, idxs[k])
        return out

    # --- internals ----------------------------------------------------------------------

    def _radius(self, cls: str) -> float:
        p = self.policy(cls)
        assert p is not None
        return p.radius_m

    def _landmark_matches(self, cls: str, pt: ProjectedPoint) -> list[LandmarkMatch]:
        if isinstance(self.map, SqliteLandmarkMap):
            return self.map.candidates(cls, pt.position, pt.covariance)
        best = self.map.associate(cls, pt.position, pt.covariance)
        return [] if best is None else [best]

    def _update_class(
        self, cls: str, pts: list[ProjectedPoint], timestamp: float, anchor: str | None
    ) -> list[SpatialAssignment | None]:
        n = len(pts)
        results: list[SpatialAssignment | None] = [None] * n

        # 1. detections -> landmarks
        matches = [self._landmark_matches(cls, p) for p in pts]
        gids = sorted({m.gid for ms in matches for m in ms})
        cost = np.full((n, len(gids)), math.inf)
        col = {g: j for j, g in enumerate(gids)}
        by_pair: dict[tuple[int, int], LandmarkMatch] = {}
        for i, ms in enumerate(matches):
            for m in ms:
                # Negative log-likelihood (squared Mahalanobis / 2 when covariances
                # are known): unlike 1 - score it does not saturate for poor matches.
                cost[i, col[m.gid]] = -math.log(max(m.score, 1e-12))
                by_pair[(i, col[m.gid])] = m
        assigned_gids: set[str] = set()
        for i, j in linear_assignment(cost):
            m = by_pair[(i, j)]
            gid = self.map.upsert(cls, pts[i].position, timestamp, m.gid, pts[i].covariance, anchor)
            assigned_gids.add(gid)
            results[i] = SpatialAssignment(i, cls, gid, False, m.score, m.distance, pts[i].position)

        # 2. leftovers -> candidates
        rest = [i for i in range(n) if results[i] is None]
        if not rest:
            return results
        cands = [c for c in self._candidates.values() if c.cls == cls]
        radius = self._radius(cls)
        g = self.settings.gating
        ccost = np.full((len(rest), len(cands)), math.inf)
        for r, i in enumerate(rest):
            for c_idx, c in enumerate(cands):
                gated = gate(
                    pts[i].position, pts[i].covariance, c.position, c.covariance, radius, g
                )
                if gated is not None:
                    ccost[r, c_idx] = gated[0]
        matched_rows = {r: cands[c] for r, c in linear_assignment(ccost)}
        self._feed_candidates(
            cls, pts, rest, matched_rows, timestamp, anchor, assigned_gids, results
        )
        self._cap()
        return results

    def _feed_candidates(
        self,
        cls: str,
        pts: list[ProjectedPoint],
        rest: list[int],
        matched_rows: dict[int, _Candidate],
        timestamp: float,
        anchor: str | None,
        assigned_gids: set[str],
        results: list[SpatialAssignment | None],
    ) -> None:
        g = self.settings.gating
        used = set(assigned_gids)
        touched: list[_Candidate] = []
        for r, i in enumerate(rest):
            cand = matched_rows.get(r)
            obs = _Obs(pts[i].position, pts[i].covariance, timestamp)
            if cand is None:
                cov = None if pts[i].covariance is None else pts[i].covariance.copy()
                cand = _Candidate(
                    next(self._ids), cls, pts[i].position.copy(), cov, timestamp, [obs]
                )
                self._candidates[cand.cid] = cand
            else:
                cand.add(obs, g.default_obs_sigma_m)
            touched.append(cand)
            res = self._maybe_promote(cand, i, pts[i], anchor, used)
            if res.gid is not None:
                used.add(res.gid)
            results[i] = res
        for cand in touched:
            cand.coobserved |= used

    def _maybe_promote(
        self,
        cand: _Candidate,
        i: int,
        pt: ProjectedPoint,
        anchor: str | None,
        used: set[str],
    ) -> SpatialAssignment:
        policy = self.policy(cand.cls)
        assert policy is not None
        if len(cand.observations) < policy.min_observations:
            return SpatialAssignment(i, cand.cls, None, False, 0.0, 0.0, pt.position, cand.cid)
        del self._candidates[cand.cid]
        target = self._existing_for(cand, used)
        gid = target
        for obs in cand.observations:
            gid = self.map.upsert(
                cand.cls, obs.position, obs.timestamp, gid, obs.covariance, anchor
            )
        assert gid is not None
        return SpatialAssignment(
            i, cand.cls, gid, target is None, 1.0 if target is None else 0.5, 0.0, pt.position
        )

    def _existing_for(self, cand: _Candidate, used: set[str]) -> str | None:
        """Landmark within the radius that the candidate is not provably distinct from."""
        if isinstance(self.map, SqliteLandmarkMap):
            near = [gid for gid, _ in self.map.within_radius(cand.cls, cand.position)]
        else:
            m = self.map.associate(cand.cls, cand.position, None)
            near = [] if m is None else [m.gid]
        for gid in near:
            if gid not in cand.coobserved and gid not in used:
                return gid
        return None

    def _expire(self, now: float) -> None:
        ttl = self.settings.candidate_ttl_s
        for cid in [c.cid for c in self._candidates.values() if now - c.last_seen > ttl]:
            del self._candidates[cid]

    def _cap(self) -> None:
        excess = len(self._candidates) - self.settings.max_candidates
        if excess > 0:
            oldest = sorted(self._candidates.values(), key=lambda c: c.last_seen)[:excess]
            for c in oldest:
                del self._candidates[c.cid]


def _with_index(res: SpatialAssignment, index: int) -> SpatialAssignment:
    return SpatialAssignment(
        index,
        res.cls,
        res.gid,
        res.is_new,
        res.score,
        res.distance,
        res.position,
        res.candidate_id,
    )
