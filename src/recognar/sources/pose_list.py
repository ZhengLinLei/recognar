"""In-memory pose source with timestamp interpolation (base of the file-based sources).

Interpolation: linear for translation, SLERP for rotation. ``pose_at`` returns None
before the first / after the last stored pose (beyond ``tolerance_s``) and when the two
bracketing poses are more than ``max_gap_s`` apart.

Poses can be stored for a *body* (robot base, GPS antenna, ...) and converted to camera
poses with a fixed extrinsic ``T_base_cam`` (``p_base = T_base_cam @ p_cam``), applied
after interpolation: ``T_world_cam = T_world_base @ T_base_cam``.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections.abc import Iterable, Sequence

import numpy as np

from recognar.core.types import FloatArray, Pose

R_BASE_OPTICAL: FloatArray = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
)
"""Rotation from an OpenCV optical camera frame (z fwd, x right, y down) to a ROS body
frame (x fwd, y left, z up): columns are the camera axes expressed in the body frame."""


# --- quaternion helpers (x, y, z, w) ----------------------------------------------------


def quat_to_matrix(q: Sequence[float] | FloatArray) -> FloatArray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(R: FloatArray) -> FloatArray:
    """Unit quaternion (x, y, z, w) with w >= 0 of a rotation matrix."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    out = np.asarray(q, dtype=np.float64)
    out /= np.linalg.norm(out)
    return -out if out[3] < 0 else out


def slerp(q0: FloatArray, q1: FloatArray, t: float) -> FloatArray:
    """Spherical linear interpolation between unit quaternions (shortest path)."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return np.asarray(out / np.linalg.norm(out), dtype=np.float64)
    theta = math.acos(min(1.0, dot))
    s = math.sin(theta)
    out = (math.sin((1 - t) * theta) / s) * a + (math.sin(t * theta) / s) * b
    return np.asarray(out, dtype=np.float64)


def make_transform(R: FloatArray, t: Sequence[float] | FloatArray) -> FloatArray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> FloatArray:
    """``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (ROS fixed-axis convention, radians)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    out: FloatArray = Rz @ Ry @ Rx
    return out


def optical_extrinsic(
    translation: Sequence[float] = (0.0, 0.0, 0.0),
    rpy: Sequence[float] = (0.0, 0.0, 0.0),
) -> FloatArray:
    """``T_base_cam`` for a camera mounted at ``translation`` on a ROS body (x fwd, y left,
    z up) and rotated by ``rpy`` (body-frame roll/pitch/yaw of the camera's *link*, e.g.
    positive pitch = tilted down), with the OpenCV optical axes."""
    R = rpy_to_matrix(*(float(v) for v in rpy)) @ R_BASE_OPTICAL
    return make_transform(R, translation)


# --- source -----------------------------------------------------------------------------


class ListPoseSource:
    """``PoseSource`` over an in-memory, time-sorted list of poses (supports streaming).

    ``add`` may be called from another thread (e.g. a ROS callback) while ``pose_at``
    is being used. Anchors and covariances are taken from the nearest stored pose.
    """

    def __init__(
        self,
        poses: Iterable[Pose] = (),
        frame_id: str = "map",
        *,
        T_base_cam: FloatArray | None = None,
        max_gap_s: float = 1.0,
        tolerance_s: float = 0.0,
        max_size: int | None = None,
    ) -> None:
        if max_gap_s <= 0 or tolerance_s < 0:
            raise ValueError("max_gap_s must be > 0 and tolerance_s >= 0")
        self._frame_id = frame_id
        self.T_base_cam = None if T_base_cam is None else np.asarray(T_base_cam, np.float64)
        if self.T_base_cam is not None and self.T_base_cam.shape != (4, 4):
            raise ValueError("T_base_cam must be 4x4")
        self.max_gap_s = max_gap_s
        self.tolerance_s = tolerance_s
        self.max_size = max_size
        self._lock = threading.Lock()
        self._times: list[float] = []
        self._poses: list[Pose] = []
        self._quats: list[FloatArray] = []
        for p in poses:
            self.add(p)

    @property
    def frame_id(self) -> str:
        return self._frame_id

    def __len__(self) -> int:
        return len(self._times)

    @property
    def time_range(self) -> tuple[float, float] | None:
        with self._lock:
            return (self._times[0], self._times[-1]) if self._times else None

    def add(self, pose: Pose) -> None:
        """Insert a (body) pose; out-of-order insertion is supported."""
        q = matrix_to_quat(pose.rotation)
        with self._lock:
            i = bisect.bisect_right(self._times, pose.timestamp)
            if i > 0 and self._times[i - 1] == pose.timestamp:
                self._poses[i - 1], self._quats[i - 1] = pose, q
                return
            self._times.insert(i, pose.timestamp)
            self._poses.insert(i, pose)
            self._quats.insert(i, q)
            if self.max_size is not None and len(self._times) > self.max_size:
                del self._times[0], self._poses[0], self._quats[0]

    def pose_at(self, timestamp: float) -> Pose | None:
        body = self.body_pose_at(timestamp)
        if body is None or self.T_base_cam is None:
            return body
        return Pose(
            timestamp=body.timestamp,
            T_world_cam=body.T_world_cam @ self.T_base_cam,
            frame_id=body.frame_id,
            covariance=body.covariance,
            anchor=body.anchor,
        )

    def body_pose_at(self, timestamp: float) -> Pose | None:
        """Interpolated stored pose (before applying ``T_base_cam``)."""
        with self._lock:
            times, poses, quats = self._times, self._poses, self._quats
            if not times:
                return None
            i = bisect.bisect_left(times, timestamp)
            if i < len(times) and times[i] == timestamp:
                return self._retime(poses[i], timestamp)
            if i == 0:
                return (
                    self._retime(poses[0], timestamp)
                    if (times[0] - timestamp <= self.tolerance_s)
                    else None
                )
            if i == len(times):
                return (
                    self._retime(poses[-1], timestamp)
                    if (timestamp - times[-1] <= self.tolerance_s)
                    else None
                )
            t0, t1 = times[i - 1], times[i]
            if t1 - t0 > self.max_gap_s:
                return None
            p0, p1 = poses[i - 1], poses[i]
            a = (timestamp - t0) / (t1 - t0)
            q = slerp(quats[i - 1], quats[i], a)
        trans = (1 - a) * p0.translation + a * p1.translation
        near = p0 if a < 0.5 else p1
        return Pose(
            timestamp=timestamp,
            T_world_cam=make_transform(quat_to_matrix(q), trans),
            frame_id=self._frame_id,
            covariance=near.covariance,
            anchor=near.anchor,
        )

    def _retime(self, pose: Pose, timestamp: float) -> Pose:
        return Pose(
            timestamp=timestamp,
            T_world_cam=pose.T_world_cam,
            frame_id=self._frame_id,
            covariance=pose.covariance,
            anchor=pose.anchor,
        )
