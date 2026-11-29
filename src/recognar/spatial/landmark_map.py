"""Persistent landmark map (SQLite, stdlib) implementing the ``LandmarkMap`` protocol.

* **Association**: same class; Euclidean distance gated by the class radius and, when a
  covariance is known (observation and/or landmark), a Mahalanobis gate on
  ``S = P_landmark + R_observation``. Candidates are ranked by Mahalanobis distance when
  available, else by Euclidean distance.
* **Fusion**: information-weighted (Kalman) update ``P' = (P^-1 + R^-1)^-1``,
  ``x' = P' (P^-1 x + R^-1 z)``, with a covariance floor so a landmark observed thousands
  of times does not become so certain that small pose drift breaks association.
* **Anchors**: each landmark remembers the pose-graph node (``Pose.anchor``) it was last
  observed from. The map stores the last known pose of every anchor (``register_anchor``
  or ``upsert(..., anchor_pose=...)``); ``reanchor`` applies to each landmark the rigid
  correction ``T_new @ inv(T_old)`` of its anchor, so landmarks follow loop closures.
* **State**: ``upsert`` never changes the lifecycle state; ``LandmarkLifecycle`` (or the
  caller) owns it through ``set_state``.

The map keeps an in-memory copy of all landmarks (write-through to SQLite), so lookups are
O(landmarks of the class) without disk I/O. Fine for up to ~10^4 landmarks.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import TracebackType

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.config import ClassPolicy, SpatialConfig
from recognar.core.ids import new_landmark_gid
from recognar.core.types import (
    CameraIntrinsics,
    FloatArray,
    Landmark,
    LandmarkMatch,
    LandmarkState,
    Mobility,
    Pose,
)
from recognar.spatial.geometry import project_to_pixel, to_camera

_SCHEMA_VERSION = 1


class LandmarkMapSettings(BaseModel):
    """Association / fusion tuning for ``SqliteLandmarkMap`` (module-local settings)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_radius_m: float = Field(1.0, gt=0)
    """Radius for classes without an explicit radius."""

    mahalanobis_gate: float = Field(4.0, gt=0)
    """Max Mahalanobis distance (3 dof; 4.0 ~ 99.9 %) when covariances are known."""

    euclidean_accept_fraction: float = Field(0.5, ge=0, le=1)
    """Within this fraction of the radius a landmark passes even if the Mahalanobis gate
    fails: protects against over-confident covariances (unmodelled pose drift)."""

    uncertainty_slack: float = Field(1.0, ge=0)
    """With covariances, the radius gate grows by up to ``mahalanobis_gate`` sigmas of
    the offset direction, capped at ``uncertainty_slack * radius``."""

    outside_radius_gate: float = Field(2.5, gt=0)
    """Max Mahalanobis distance for a match farther than the radius (inside the slack)."""

    default_obs_sigma_m: float = Field(0.3, gt=0)
    """Isotropic std-dev assumed for observations without covariance (for fusion)."""

    min_sigma_m: float = Field(0.1, gt=0)
    """Floor on the landmark position std-dev after fusion."""

    in_view_margin: float = Field(0.05, ge=0, lt=0.5)
    """Fraction of the image size excluded at each border in ``in_view``."""

    in_view_min_depth_m: float = Field(0.3, gt=0)


def radii_from_policies(policies: Mapping[str, ClassPolicy]) -> dict[str, float]:
    """``radius_m`` of every static / semi-static class policy."""
    return {cls: p.radius_m for cls, p in policies.items() if p.mobility is not Mobility.DYNAMIC}


def _arr_to_json(a: FloatArray | None) -> str | None:
    return None if a is None else json.dumps([float(v) for v in np.asarray(a).reshape(-1)])


def _json_to_arr(s: str | None, shape: tuple[int, ...]) -> FloatArray | None:
    if s is None:
        return None
    return np.asarray(json.loads(s), dtype=np.float64).reshape(shape)


def _sym(cov: FloatArray) -> FloatArray:
    out: FloatArray = 0.5 * (cov + cov.T)
    return out


def gate(  # noqa: PLR0911
    position: FloatArray,
    covariance: FloatArray | None,
    ref_position: FloatArray,
    ref_covariance: FloatArray | None,
    radius: float,
    settings: LandmarkMapSettings,
) -> tuple[float, float, float] | None:
    """Gate an observation against a reference point (landmark or candidate).

    Returns ``(cost, distance, score)`` or None if gated out. ``cost`` in [0, ~1] ranks
    candidates (lower is better); ``distance`` is Mahalanobis if any covariance is known,
    else Euclidean; ``score`` in [0, 1] (1 = exact match).
    """
    diff = np.asarray(position, dtype=np.float64) - ref_position
    dist = float(np.linalg.norm(diff))
    if covariance is None and ref_covariance is None:
        if dist > radius:
            return None
        return dist / radius, dist, 1.0 - dist / radius
    if dist > radius * (1.0 + settings.uncertainty_slack):
        return None
    S = np.eye(3) * 1e-9
    if covariance is not None:
        S = S + covariance
    if ref_covariance is not None:
        S = S + ref_covariance
    g = settings.mahalanobis_gate
    try:
        d_m = float(math.sqrt(max(0.0, float(diff @ np.linalg.solve(S, diff)))))
    except np.linalg.LinAlgError:
        d_m = dist / radius * g
    # The radius widens with the uncertainty along the offset direction (a far, noisy
    # depth reading may land outside R), capped at ``(1 + uncertainty_slack) * R``.
    if dist > radius:
        u = diff / dist
        sigma_dir = math.sqrt(max(0.0, float(u @ S @ u)))
        if dist > radius + min(settings.uncertainty_slack * radius, g * sigma_dir):
            return None
        if d_m > settings.outside_radius_gate:
            return None  # beyond the physical radius only strong agreement is accepted
    if d_m > g and dist > settings.euclidean_accept_fraction * radius:
        return None
    return d_m / g, d_m, float(math.exp(-0.5 * d_m * d_m))


class SqliteLandmarkMap:
    """Persistent ``LandmarkMap`` backed by a SQLite file (``SpatialConfig.map_path``).

    Use ``":memory:"`` as path for a throw-away map. Thread-safe (one lock).
    """

    def __init__(
        self,
        config: SpatialConfig | None = None,
        radius_m: Mapping[str, float] | None = None,
        *,
        path: str | Path | None = None,
        intrinsics: CameraIntrinsics | None = None,
        settings: LandmarkMapSettings | None = None,
    ) -> None:
        self.config = config or SpatialConfig()
        self.settings = settings or LandmarkMapSettings()
        self._radius = dict(radius_m or {})
        self.intrinsics = intrinsics
        """Default intrinsics for ``in_view`` (field-of-view test)."""

        db_path = str(path if path is not None else self.config.map_path)
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._create_schema()
        self._lms: dict[str, Landmark] = {}
        self._state_since: dict[str, float] = {}
        self._anchors: dict[str, FloatArray] = {}
        self._load()

    # --- persistence --------------------------------------------------------------------

    def _create_schema(self) -> None:
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS landmarks (
                    gid TEXT PRIMARY KEY,
                    cls TEXT NOT NULL,
                    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL,
                    covariance TEXT,
                    frame_id TEXT NOT NULL,
                    first_seen REAL NOT NULL,
                    last_seen REAL NOT NULL,
                    num_observations INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    state_since REAL NOT NULL,
                    anchor TEXT,
                    label TEXT
                )"""
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS landmarks_cls ON landmarks (cls)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS anchors (anchor TEXT PRIMARY KEY, T TEXT NOT NULL)"
            )
            row = self._db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO meta VALUES ('schema_version', ?)", (str(_SCHEMA_VERSION),)
                )
                self._db.execute("INSERT INTO meta VALUES ('frame_id', ?)", (self.config.frame_id,))
            elif int(row[0]) != _SCHEMA_VERSION:
                raise RuntimeError(f"unsupported landmark map schema version {row[0]}")
            frame = self._db.execute("SELECT value FROM meta WHERE key='frame_id'").fetchone()
            if frame is not None and frame[0] != self.config.frame_id:
                raise ValueError(
                    f"landmark map is in frame {frame[0]!r}, config expects "
                    f"{self.config.frame_id!r}"
                )

    def _load(self) -> None:
        rows = self._db.execute(
            "SELECT gid, cls, x, y, z, covariance, frame_id, first_seen, last_seen,"
            " num_observations, state, state_since, anchor, label FROM landmarks"
        ).fetchall()
        for r in rows:
            lm = Landmark(
                gid=r[0],
                cls=r[1],
                position=np.array([r[2], r[3], r[4]], dtype=np.float64),
                frame_id=r[6],
                first_seen=r[7],
                last_seen=r[8],
                num_observations=r[9],
                state=LandmarkState(r[10]),
                covariance=_json_to_arr(r[5], (3, 3)),
                anchor=r[12],
                label=r[13],
            )
            self._lms[lm.gid] = lm
            self._state_since[lm.gid] = float(r[11])
        for a, t in self._db.execute("SELECT anchor, T FROM anchors").fetchall():
            T = _json_to_arr(t, (4, 4))
            assert T is not None
            self._anchors[a] = T

    def _write(self, lm: Landmark) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO landmarks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                lm.gid,
                lm.cls,
                float(lm.position[0]),
                float(lm.position[1]),
                float(lm.position[2]),
                _arr_to_json(lm.covariance),
                lm.frame_id,
                lm.first_seen,
                lm.last_seen,
                lm.num_observations,
                lm.state.value,
                self._state_since.get(lm.gid, lm.first_seen),
                lm.anchor,
                lm.label,
            ),
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> SqliteLandmarkMap:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # --- protocol -----------------------------------------------------------------------

    @property
    def frame_id(self) -> str:
        return self.config.frame_id

    def radius_for(self, cls: str) -> float:
        return self._radius.get(cls, self.settings.default_radius_m)

    def candidates(
        self, cls: str, position: FloatArray, covariance: FloatArray | None = None
    ) -> list[LandmarkMatch]:
        """All landmarks of ``cls`` that pass the gates, best first."""
        radius = self.radius_for(cls)
        pos = np.asarray(position, dtype=np.float64)
        out: list[tuple[float, LandmarkMatch]] = []
        with self._lock:
            lms = [lm for lm in self._lms.values() if lm.cls == cls]
        for lm in lms:
            gated = gate(pos, covariance, lm.position, lm.covariance, radius, self.settings)
            if gated is not None:
                out.append((gated[0], LandmarkMatch(lm.gid, gated[1], gated[2])))
        out.sort(key=lambda t: t[0])
        return [m for _, m in out]

    def within_radius(self, cls: str, position: FloatArray) -> list[tuple[str, float]]:
        """``(gid, euclidean distance)`` of every landmark of ``cls`` within its radius."""
        radius = self.radius_for(cls)
        pos = np.asarray(position, dtype=np.float64)
        with self._lock:
            found = [
                (lm.gid, float(np.linalg.norm(pos - lm.position)))
                for lm in self._lms.values()
                if lm.cls == cls
            ]
        return sorted((f for f in found if f[1] <= radius), key=lambda f: f[1])

    def associate(
        self, cls: str, position: FloatArray, covariance: FloatArray | None = None
    ) -> LandmarkMatch | None:
        found = self.candidates(cls, position, covariance)
        return found[0] if found else None

    def upsert(
        self,
        cls: str,
        position: FloatArray,
        timestamp: float,
        gid: str | None = None,
        covariance: FloatArray | None = None,
        anchor: str | None = None,
        *,
        anchor_pose: Pose | FloatArray | None = None,
    ) -> str:
        """Fuse an observation into ``gid`` or create a landmark (new gid if None/unknown).

        ``anchor_pose`` (pose of the ``anchor`` node, as a ``Pose`` or 4x4) registers the
        anchor's current pose, needed later by ``reanchor``.
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        obs_cov = None if covariance is None else _sym(np.asarray(covariance, dtype=np.float64))
        with self._lock, self._db:
            if anchor is not None and anchor_pose is not None:
                self._set_anchor(anchor, anchor_pose)
            lm = self._lms.get(gid) if gid is not None else None
            if lm is None:
                gid = gid or new_landmark_gid()
                lm = Landmark(
                    gid=gid,
                    cls=cls,
                    position=pos,
                    frame_id=self.frame_id,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    num_observations=1,
                    covariance=None if obs_cov is None else self._floor(obs_cov),
                    anchor=anchor,
                )
                self._state_since[gid] = timestamp
            else:
                if lm.cls != cls:
                    raise ValueError(f"landmark {gid} is a {lm.cls!r}, not a {cls!r}")
                new_pos, new_cov = self._fuse(lm, pos, obs_cov)
                lm = replace(
                    lm,
                    position=new_pos,
                    covariance=new_cov,
                    first_seen=min(lm.first_seen, timestamp),
                    last_seen=max(lm.last_seen, timestamp),
                    num_observations=lm.num_observations + 1,
                    anchor=anchor or lm.anchor,
                )
            self._lms[lm.gid] = lm
            self._write(lm)
            return lm.gid

    def get(self, gid: str) -> Landmark | None:
        with self._lock:
            return self._lms.get(gid)

    def in_view(
        self,
        pose: Pose,
        max_range_m: float,
        *,
        intrinsics: CameraIntrinsics | None = None,
    ) -> list[Landmark]:
        """Landmarks within ``max_range_m`` and, if intrinsics are known (argument or the
        map default), inside the image (minus ``in_view_margin``). Occlusions are not
        modelled."""
        intr = intrinsics or self.intrinsics
        s = self.settings
        out: list[Landmark] = []
        with self._lock:
            lms = list(self._lms.values())
        for lm in lms:
            p_cam = to_camera(pose, lm.position)
            if float(np.linalg.norm(p_cam)) > max_range_m:
                continue
            if intr is not None:
                if p_cam[2] < s.in_view_min_depth_m:
                    continue
                px = project_to_pixel(p_cam, intr)
                if px is None:
                    continue
                mx, my = s.in_view_margin * intr.width, s.in_view_margin * intr.height
                if not (mx <= px[0] <= intr.width - mx and my <= px[1] <= intr.height - my):
                    continue
            out.append(lm)
        return out

    def set_state(self, gid: str, state: LandmarkState, timestamp: float) -> None:
        with self._lock, self._db:
            lm = self._lms.get(gid)
            if lm is None:
                raise KeyError(gid)
            if lm.state is state:
                return
            lm = replace(lm, state=state)
            self._lms[gid] = lm
            self._state_since[gid] = timestamp
            self._write(lm)

    def reanchor(self, anchor_poses: dict[str, Pose]) -> None:
        """Apply each anchor's correction ``T_new @ inv(T_old)`` to its landmarks.

        Anchors whose previous pose was never registered are just registered (their
        landmarks cannot be corrected, as the old pose is unknown).
        """
        with self._lock, self._db:
            deltas: dict[str, FloatArray] = {}
            for anchor, pose in anchor_poses.items():
                old = self._anchors.get(anchor)
                if old is not None:
                    deltas[anchor] = pose.T_world_cam @ np.linalg.inv(old)
                self._set_anchor(anchor, pose)
            for lm in list(self._lms.values()):
                if lm.anchor is None or lm.anchor not in deltas:
                    continue
                D = deltas[lm.anchor]
                R = D[:3, :3]
                pos = R @ lm.position + D[:3, 3]
                cov = None if lm.covariance is None else _sym(R @ lm.covariance @ R.T)
                moved = replace(lm, position=pos, covariance=cov)
                self._lms[lm.gid] = moved
                self._write(moved)

    def delete(self, gid: str) -> None:
        with self._lock, self._db:
            self._lms.pop(gid, None)
            self._state_since.pop(gid, None)
            self._db.execute("DELETE FROM landmarks WHERE gid = ?", (gid,))

    # --- extras -------------------------------------------------------------------------

    def register_anchor(self, anchor: str, pose: Pose | FloatArray) -> None:
        """Record the current pose of pose-graph node ``anchor`` (4x4 ``T_world_anchor``)."""
        with self._lock, self._db:
            self._set_anchor(anchor, pose)

    def anchor_pose(self, anchor: str) -> FloatArray | None:
        with self._lock:
            return self._anchors.get(anchor)

    def landmarks(
        self, cls: str | None = None, states: Iterable[LandmarkState] | None = None
    ) -> list[Landmark]:
        wanted = None if states is None else set(states)
        with self._lock:
            return [
                lm
                for lm in self._lms.values()
                if (cls is None or lm.cls == cls) and (wanted is None or lm.state in wanted)
            ]

    def state_since(self, gid: str) -> float | None:
        """Timestamp of the last state change of ``gid`` (creation time if none)."""
        with self._lock:
            return self._state_since.get(gid)

    def set_label(self, gid: str, label: str | None) -> None:
        with self._lock, self._db:
            lm = self._lms[gid]
            lm = replace(lm, label=label)
            self._lms[gid] = lm
            self._write(lm)

    def __len__(self) -> int:
        with self._lock:
            return len(self._lms)

    # --- internals ----------------------------------------------------------------------

    def _set_anchor(self, anchor: str, pose: Pose | FloatArray) -> None:
        T = pose.T_world_cam if isinstance(pose, Pose) else np.asarray(pose, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError("anchor pose must be 4x4")
        self._anchors[anchor] = np.array(T, dtype=np.float64)
        self._db.execute("INSERT OR REPLACE INTO anchors VALUES (?, ?)", (anchor, _arr_to_json(T)))

    def _floor(self, cov: FloatArray) -> FloatArray:
        """Clamp eigenvalues to ``min_sigma_m**2``."""
        w, V = np.linalg.eigh(_sym(cov))
        w = np.maximum(w, self.settings.min_sigma_m**2)
        out: FloatArray = (V * w) @ V.T
        return out

    def _fuse(
        self, lm: Landmark, z: FloatArray, R_obs: FloatArray | None
    ) -> tuple[FloatArray, FloatArray | None]:
        if lm.covariance is None and R_obs is None:
            n = lm.num_observations
            return (lm.position * n + z) / (n + 1), None
        default = np.eye(3) * self.settings.default_obs_sigma_m**2
        P = lm.covariance if lm.covariance is not None else default / lm.num_observations
        R = R_obs if R_obs is not None else default
        P_inv = np.linalg.inv(P)
        R_inv = np.linalg.inv(R)
        P_new = np.linalg.inv(P_inv + R_inv)
        x_new = P_new @ (P_inv @ lm.position + R_inv @ z)
        return np.asarray(x_new, dtype=np.float64), self._floor(P_new)
