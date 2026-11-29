"""Project 2D detections to 3D world points with a covariance.

Frame conventions
-----------------
* **Camera frame** (OpenCV / optical): origin at the optical centre, ``+z`` forward
  (along the optical axis), ``+x`` right, ``+y`` down in the image.
* **World frame**: whatever frame the ``PoseSource`` publishes (``Pose.frame_id``), assumed
  to be *z-up* (ROS REP-103 ``map`` / ``odom`` / local ENU). ``Pose.T_world_cam`` maps
  camera-frame points into it: ``p_world = T_world_cam @ p_cam``.
* A pixel ``(u, v)`` back-projects to the camera ray ``K^-1 [u, v, 1]^T``.

Methods (tried in the order of ``SpatialConfig.depth_sources``)
---------------------------------------------------------------
* ``sensor``: robust depth (median of the valid pixels of the central part of the box, or
  of the mask) from an aligned depth image; the bbox centre is back-projected at that depth.
* ``triangulation``: bearing rays to the bbox centre from several views of the same track
  with known poses, intersected in a weighted least-squares sense (``TriangulationAccumulator``).
* ``ground_plane``: the bottom-centre of the bbox is intersected with a horizontal ground
  plane in the world frame (see ``ProjectionSettings.ground_height_mode``).

Every method returns a ``ProjectedPoint`` whose 3x3 world covariance grows with range and
with the method's uncertainty; the camera pose covariance (if any) is added on top.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.config import DepthSource, SpatialConfig
from recognar.core.types import CameraIntrinsics, Detection, FloatArray, Frame, Pose

_EPS = 1e-9


class ProjectionSettings(BaseModel):
    """Noise model and thresholds for 2D -> 3D projection (module-local settings)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pixel_sigma_px: float = Field(3.0, gt=0)
    """Std-dev of the bbox reference pixel (centre / bottom-centre), in pixels."""

    min_range_m: float = Field(0.1, gt=0)

    default_pose_sigma_m: float = Field(0.2, ge=0)
    """Isotropic position std-dev added when the ``Pose`` has no covariance: models the
    localisation repeatability between visits (SLAM / odometry drift)."""

    # --- sensor depth ---------------------------------------------------------------
    sensor_center_fraction: float = Field(0.5, gt=0, le=1)
    """Fraction of the bbox width/height (centred) whose depth pixels are used."""

    sensor_min_valid_fraction: float = Field(0.1, gt=0, le=1)
    """Minimum fraction of valid (finite, > 0) depth pixels in the region."""

    sensor_sigma_m: float = Field(0.02, ge=0)
    sensor_sigma_quadratic: float = Field(0.003, ge=0)
    """Depth std-dev = ``sensor_sigma_m + sensor_sigma_quadratic * z**2`` (stereo-like)."""

    # --- triangulation --------------------------------------------------------------
    min_parallax_deg: float = Field(3.0, gt=0)
    """Largest angle between any two bearing rays must reach this."""

    min_views: int = Field(2, ge=2)
    max_views: int = Field(30, ge=2)
    min_baseline_step_m: float = Field(0.05, ge=0)
    """A new view is stored only if the camera moved at least this far since the last one."""

    track_ttl_s: float = Field(30.0, gt=0)
    """Accumulators of tracks not updated for this long are dropped."""

    max_tracks: int = Field(512, gt=0)

    # --- ground plane ---------------------------------------------------------------
    ground_height_mode: Literal["auto", "pose", "config"] = "auto"
    """``pose``: ground is the plane ``z = 0`` of the world frame (camera height = pose z).
    ``config``: ground is ``SpatialConfig.camera_height_m`` below the camera (pose z is
    ignored; use with GPS altitude or 2D odometry). ``auto``: ``pose`` if the pose z is
    meaningful (>= ``min_camera_height_m``), else ``config``."""

    min_camera_height_m: float = Field(0.05, gt=0)
    ground_min_depression_deg: float = Field(5.0, ge=0, lt=90)
    """Reject rays flatter than this below the horizon: range error grows as
    ``1 / tan(depression)`` (at 5 deg and 1.2 m camera height: ~14 m max range)."""

    pitch_sigma_rad: float = Field(0.02, ge=0)
    """Uncertainty of the camera tilt w.r.t. the ground (flatness, pose error)."""

    height_sigma_m: float = Field(0.05, ge=0)
    ground_vertical_sigma_m: float = Field(0.5, ge=0)
    """Extra vertical std-dev: a ground-plane point is the *foot* of the object, while other
    methods measure its centre; a loose z lets both associate with the same landmark."""


@dataclass(frozen=True, slots=True)
class ProjectedPoint:
    """A detection projected into the world frame."""

    position: FloatArray
    """xyz in the pose frame."""

    covariance: FloatArray
    """3x3 world-frame covariance."""

    method: DepthSource
    range_m: float
    """Distance from the camera centre."""


# --- basic geometry ---------------------------------------------------------------------


def pixel_ray(u: float, v: float, intrinsics: CameraIntrinsics) -> FloatArray:
    """Unit bearing (camera frame) through pixel ``(u, v)``."""
    ray = np.array(
        [(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0],
        dtype=np.float64,
    )
    return ray / np.linalg.norm(ray)


def to_world(pose: Pose, p_cam: FloatArray) -> FloatArray:
    out: FloatArray = pose.rotation @ np.asarray(p_cam, dtype=np.float64) + pose.translation
    return out


def to_camera(pose: Pose, p_world: FloatArray) -> FloatArray:
    out: FloatArray = pose.rotation.T @ (np.asarray(p_world, dtype=np.float64) - pose.translation)
    return out


def project_to_pixel(p_cam: FloatArray, intrinsics: CameraIntrinsics) -> tuple[float, float] | None:
    """Pixel of a camera-frame point, or None if it is behind the camera."""
    z = float(p_cam[2])
    if z <= _EPS:
        return None
    return (
        intrinsics.fx * float(p_cam[0]) / z + intrinsics.cx,
        intrinsics.fy * float(p_cam[1]) / z + intrinsics.cy,
    )


def ray_covariance(
    direction: FloatArray, range_m: float, along_sigma: float, lateral_sigma: float
) -> FloatArray:
    """Covariance of a point on a ray: ``along_sigma`` along it, ``lateral_sigma`` across."""
    d = direction / np.linalg.norm(direction)
    outer = np.outer(d, d)
    cov: FloatArray = along_sigma**2 * outer + lateral_sigma**2 * (np.eye(3) - outer)
    return cov


def _pose_position_cov(pose: Pose, s: ProjectionSettings) -> FloatArray:
    if pose.covariance is None:
        return np.eye(3) * s.default_pose_sigma_m**2
    cov: FloatArray = np.asarray(pose.covariance[:3, :3], dtype=np.float64)
    return cov


def _pose_angle_sigma(pose: Pose) -> float:
    if pose.covariance is None:
        return 0.0
    return float(math.sqrt(max(0.0, float(np.max(np.diag(pose.covariance)[3:])))))


def _lateral_sigma(range_m: float, intrinsics: CameraIntrinsics, s: ProjectionSettings) -> float:
    f = 0.5 * (intrinsics.fx + intrinsics.fy)
    return range_m * s.pixel_sigma_px / f


# --- sensor depth -----------------------------------------------------------------------


def robust_depth(
    det: Detection, depth: FloatArray, settings: ProjectionSettings | None = None
) -> tuple[float, float] | None:
    """Median depth and a robust spread (1.4826 * MAD) inside the detection.

    Uses the mask if present, else the central ``sensor_center_fraction`` of the bbox.
    Zero, negative and non-finite pixels are ignored. None if too few valid pixels.
    """
    s = settings or ProjectionSettings()
    h, w = depth.shape
    x1, y1, x2, y2 = (float(v) for v in det.bbox_xyxy)
    if det.mask is not None and det.mask.shape == depth.shape and det.mask.any():
        values = depth[det.mask]
    else:
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        hw = max(0.5, (x2 - x1) * s.sensor_center_fraction / 2.0)
        hh = max(0.5, (y2 - y1) * s.sensor_center_fraction / 2.0)
        c0, c1 = max(0, math.floor(cx - hw)), min(w, math.ceil(cx + hw))
        r0, r1 = max(0, math.floor(cy - hh)), min(h, math.ceil(cy + hh))
        if c1 <= c0 or r1 <= r0:
            return None
        values = depth[r0:r1, c0:c1].reshape(-1)
    if values.size == 0:
        return None
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values) & (values > 0)]
    if valid.size == 0 or valid.size < s.sensor_min_valid_fraction * values.size:
        return None
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med))) * 1.4826
    return med, mad


def project_sensor(
    det: Detection,
    frame: Frame,
    pose: Pose,
    settings: ProjectionSettings | None = None,
    max_range_m: float = math.inf,
) -> ProjectedPoint | None:
    """Back-project the bbox centre at the robust sensor depth."""
    s = settings or ProjectionSettings()
    if frame.depth is None or frame.intrinsics is None:
        return None
    est = robust_depth(det, frame.depth, s)
    if est is None:
        return None
    z, spread = est
    u, v = det.center
    ray = pixel_ray(float(u), float(v), frame.intrinsics)
    rng = z / float(ray[2])  # depth is along the optical axis, not the ray
    if rng < s.min_range_m or rng > max_range_m:
        return None
    p_cam = ray * rng
    # Spread (object extent along the ray / noise) is capped to avoid huge covariances
    # on boxes that overlap the background.
    along = s.sensor_sigma_m + s.sensor_sigma_quadratic * z * z + min(spread, 0.5 * z) * 0.25
    lateral = _lateral_sigma(rng, frame.intrinsics, s)
    cov_cam = ray_covariance(ray, rng, along, lateral)
    R = pose.rotation
    cov = R @ cov_cam @ R.T + _pose_position_cov(pose, s)
    cov += np.eye(3) * (rng * _pose_angle_sigma(pose)) ** 2
    return ProjectedPoint(to_world(pose, p_cam), cov, DepthSource.SENSOR, rng)


# --- ground plane -----------------------------------------------------------------------


def project_ground_plane(
    det: Detection,
    intrinsics: CameraIntrinsics,
    pose: Pose,
    camera_height_m: float | None = None,
    settings: ProjectionSettings | None = None,
    max_range_m: float = math.inf,
) -> ProjectedPoint | None:
    """Intersect the ray through the bbox bottom-centre with a horizontal ground plane.

    Assumptions: the world frame is z-up, the ground is flat and horizontal near the
    object, and the object touches the ground at the bottom edge of its box (true for
    fires, racks, doors, people; *not* for traffic lights on a pole whose base is hidden).
    """
    s = settings or ProjectionSettings()
    cam_z = float(pose.translation[2])
    mode = s.ground_height_mode
    if mode == "auto":
        mode = "pose" if cam_z >= s.min_camera_height_m else "config"
    if mode == "pose":
        height = cam_z
        ground_z = 0.0
    else:
        if camera_height_m is None:
            return None
        height = camera_height_m
        ground_z = cam_z - camera_height_m
    if height < s.min_camera_height_m:
        return None
    x1, _, x2, y2 = (float(v) for v in det.bbox_xyxy)
    ray_cam = pixel_ray((x1 + x2) / 2.0, y2, intrinsics)
    d = pose.rotation @ ray_cam
    if d[2] >= -_EPS:
        return None  # ray at or above the horizon
    if -float(d[2]) < math.sin(math.radians(s.ground_min_depression_deg)):
        return None  # too flat: range would be meaningless
    t = (ground_z - cam_z) / float(d[2])
    rng = t
    if rng < s.min_range_m or rng > max_range_m:
        return None
    point = pose.translation + t * d
    # Depression angle below the horizon; range error from a tilt error dθ is
    # dr ≈ r / tan(θ) * dθ, from a height error dh it is dr ≈ r / h * dh.
    sin_dep = max(-float(d[2]), 1e-3)
    tan_dep = sin_dep / max(math.sqrt(1.0 - sin_dep * sin_dep), 1e-3)
    pitch_sigma = math.hypot(s.pitch_sigma_rad, _pose_angle_sigma(pose))
    along = math.hypot(rng / tan_dep * pitch_sigma, rng / height * s.height_sigma_m)
    lateral = _lateral_sigma(rng, intrinsics, s)
    horiz = np.array([d[0], d[1], 0.0])
    norm = float(np.linalg.norm(horiz))
    horiz = horiz / norm if norm > _EPS else np.array([1.0, 0.0, 0.0])
    side = np.cross(np.array([0.0, 0.0, 1.0]), horiz)
    cov = along**2 * np.outer(horiz, horiz) + lateral**2 * np.outer(side, side)
    cov[2, 2] += s.ground_vertical_sigma_m**2 + s.height_sigma_m**2
    cov += _pose_position_cov(pose, s)
    return ProjectedPoint(np.asarray(point, dtype=np.float64), cov, DepthSource.GROUND_PLANE, rng)


# --- triangulation ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _View:
    origin: FloatArray
    direction: FloatArray
    sigma_rad: float
    timestamp: float


class TriangulationAccumulator:
    """Collects bearing rays of one track and intersects them.

    ``add`` stores a view only if the camera moved by ``min_baseline_step_m`` since the
    previously stored one; ``estimate`` returns None until ``min_views`` views spanning at
    least ``min_parallax_deg`` exist and the solution lies in front of every camera.
    """

    def __init__(self, settings: ProjectionSettings | None = None) -> None:
        self.settings = settings or ProjectionSettings()
        self._views: list[_View] = []
        self.last_update = -math.inf

    def __len__(self) -> int:
        return len(self._views)

    def add(
        self, pixel: Sequence[float] | FloatArray, intrinsics: CameraIntrinsics, pose: Pose
    ) -> bool:
        """Add a bearing observation; returns whether it was stored."""
        s = self.settings
        self.last_update = pose.timestamp
        origin = np.array(pose.translation, dtype=np.float64)
        if self._views:
            step = float(np.linalg.norm(origin - self._views[-1].origin))
            if step < s.min_baseline_step_m:
                return False
        direction = pose.rotation @ pixel_ray(float(pixel[0]), float(pixel[1]), intrinsics)
        f = 0.5 * (intrinsics.fx + intrinsics.fy)
        sigma = math.hypot(s.pixel_sigma_px / f, _pose_angle_sigma(pose))
        self._views.append(_View(origin, direction, sigma, pose.timestamp))
        if len(self._views) > s.max_views:
            del self._views[1]  # keep the first view: it maximises the baseline
        return True

    def max_parallax_deg(self) -> float:
        if len(self._views) < 2:
            return 0.0
        dirs = np.stack([v.direction for v in self._views])
        cosines = np.clip(dirs @ dirs.T, -1.0, 1.0)
        return float(np.degrees(np.arccos(np.min(cosines))))

    def estimate(self, max_range_m: float = math.inf) -> ProjectedPoint | None:
        s = self.settings
        if len(self._views) < s.min_views or self.max_parallax_deg() < s.min_parallax_deg:
            return None
        origins = np.stack([v.origin for v in self._views])
        dirs = np.stack([v.direction for v in self._views])
        sig = np.array([v.sigma_rad for v in self._views])
        projs = np.eye(3)[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
        weights = np.ones(len(self._views))
        x = np.zeros(3)
        A = np.eye(3)
        for _ in range(3):  # re-weight by range: lateral error grows with distance
            A = np.einsum("n,nij->ij", weights, projs)
            b = np.einsum("n,nij,nj->i", weights, projs, origins)
            if np.linalg.cond(A) > 1e10:
                return None
            x = np.linalg.solve(A, b)
            ranges = np.maximum(np.linalg.norm(x - origins, axis=1), s.min_range_m)
            weights = 1.0 / (sig * ranges) ** 2
        rel = x - origins
        if np.any(np.einsum("ij,ij->i", rel, dirs) <= s.min_range_m):
            return None  # behind (or at) some camera
        rng = float(np.linalg.norm(x - origins[-1]))
        if rng > max_range_m:
            return None
        cov = np.linalg.inv(A)
        # Inflate by the normalised residual if the rays disagree more than expected.
        perp = np.einsum("nij,nj->ni", projs, rel)
        chi2 = float(np.sum(weights * np.einsum("ni,ni->n", perp, perp)))
        dof = max(1, 2 * len(self._views) - 3)
        cov = cov * max(1.0, chi2 / dof)
        return ProjectedPoint(x, cov, DepthSource.TRIANGULATION, rng)


class TriangulationBank:
    """Per-track ``TriangulationAccumulator``s keyed by ``(camera_id, track_id)``."""

    def __init__(self, settings: ProjectionSettings | None = None) -> None:
        self.settings = settings or ProjectionSettings()
        self._acc: OrderedDict[tuple[str, int], TriangulationAccumulator] = OrderedDict()

    def __len__(self) -> int:
        return len(self._acc)

    def get(self, camera_id: str, track_id: int) -> TriangulationAccumulator:
        key = (camera_id, track_id)
        acc = self._acc.get(key)
        if acc is None:
            acc = TriangulationAccumulator(self.settings)
            self._acc[key] = acc
        self._acc.move_to_end(key)
        while len(self._acc) > self.settings.max_tracks:
            self._acc.popitem(last=False)
        return acc

    def prune(self, now: float) -> None:
        ttl = self.settings.track_ttl_s
        for key in [k for k, a in self._acc.items() if now - a.last_update > ttl]:
            del self._acc[key]

    def clear(self) -> None:
        self._acc.clear()


# --- façade -----------------------------------------------------------------------------


class SpatialProjector:
    """Projects detections with the methods of ``SpatialConfig.depth_sources`` in order.

    Keeps per-track triangulation state: call ``project`` once per detection per frame
    (each call also feeds the track's accumulator) and ``reset`` between sequences.
    """

    def __init__(
        self, config: SpatialConfig | None = None, settings: ProjectionSettings | None = None
    ) -> None:
        self.config = config or SpatialConfig()
        self.settings = settings or ProjectionSettings()
        self.bank = TriangulationBank(self.settings)

    def project(self, frame: Frame, pose: Pose, det: Detection) -> ProjectedPoint | None:
        intr = frame.intrinsics
        if intr is None:
            return None
        acc: TriangulationAccumulator | None = None
        if DepthSource.TRIANGULATION in self.config.depth_sources and det.track_id is not None:
            acc = self.bank.get(frame.camera_id, det.track_id)
            acc.add(det.center, intr, pose)
        max_r = self.config.max_range_m
        for method in self.config.depth_sources:
            out: ProjectedPoint | None = None
            if method is DepthSource.SENSOR:
                out = project_sensor(det, frame, pose, self.settings, max_r)
            elif method is DepthSource.TRIANGULATION:
                out = acc.estimate(max_r) if acc is not None else None
            else:
                out = project_ground_plane(
                    det, intr, pose, self.config.camera_height_m, self.settings, max_r
                )
            if out is not None:
                return out
        return None

    def project_all(
        self, frame: Frame, pose: Pose, detections: Sequence[Detection]
    ) -> list[ProjectedPoint | None]:
        out = [self.project(frame, pose, d) for d in detections]
        self.bank.prune(frame.timestamp)
        return out

    def reset(self) -> None:
        self.bank.clear()


def look_at(
    position: Sequence[float] | FloatArray,
    target: Sequence[float] | FloatArray,
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> FloatArray:
    """``T_world_cam`` of an OpenCV camera at ``position`` looking at ``target`` in a
    z-up world (image ``y`` points towards ``-up``)."""
    p = np.asarray(position, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - p
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("viewing direction is parallel to up")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p
    return T
