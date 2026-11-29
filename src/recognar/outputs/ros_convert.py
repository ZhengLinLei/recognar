"""Pure conversion helpers between Recognar types and ROS 2 message fields.

Nothing here imports ``rclpy`` or any ROS message package, so the logic is unit-tested
on any machine. ROS messages are handled through plain dicts (``observation_to_fields``)
and duck typing (``apply_fields`` sets attributes recursively on any message object).

Field layout matches ``ros2/recognar_msgs/msg/Identity.msg``:

    string gid, cls, domain, mobility, camera_id, label, state
    int64 track_id                    (-1 = none)
    float32 confidence
    float32[4] bbox_xyxy
    builtin_interfaces/Time stamp, first_seen, last_seen
    bool is_new, is_enrolled, has_world_position
    geometry_msgs/Point world_position
    string[] evidence_keys
    float32[] evidence_values
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from recognar.core.types import (
    CameraIntrinsics,
    Domain,
    EventType,
    FloatArray,
    IdentityEvent,
    IdentityObservation,
    ImageArray,
    LandmarkState,
    Mobility,
    Pose,
)

NO_TRACK_ID = -1
_NS = 1_000_000_000

# --- time ---------------------------------------------------------------------------


def stamp_to_seconds(sec: int, nanosec: int) -> float:
    """ROS ``builtin_interfaces/Time`` -> float seconds."""
    return float(sec) + float(nanosec) / _NS


def seconds_to_stamp(t: float) -> tuple[int, int]:
    """Float seconds -> ``(sec, nanosec)`` with ``0 <= nanosec < 1e9`` (floor semantics,
    so negative times stay valid)."""
    total_ns = round(t * _NS)
    sec, nanosec = divmod(total_ns, _NS)
    return int(sec), int(nanosec)


def stamp_fields(t: float) -> dict[str, int]:
    sec, nanosec = seconds_to_stamp(t)
    return {"sec": sec, "nanosec": nanosec}


def msg_stamp_to_seconds(stamp: Any) -> float:
    """Seconds from any object with ``sec`` and ``nanosec`` attributes."""
    return stamp_to_seconds(int(stamp.sec), int(stamp.nanosec))


# --- poses --------------------------------------------------------------------------


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> FloatArray:
    """Unit quaternion (ROS order x, y, z, w) -> 3x3 rotation matrix."""
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n == 0.0 or not math.isfinite(n):
        raise ValueError("quaternion must be non-zero and finite")
    x, y, z, w = (float(v) for v in q / n)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quaternion(R: FloatArray) -> tuple[float, float, float, float]:
    """3x3 rotation matrix -> unit quaternion ``(x, y, z, w)`` with ``w >= 0``."""
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def pose_to_matrix(position: Sequence[float], orientation: Sequence[float]) -> FloatArray:
    """Translation ``(x, y, z)`` + quaternion ``(x, y, z, w)`` -> 4x4 transform."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_matrix(*(float(v) for v in orientation))
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return T


def matrix_to_pose(T: FloatArray) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """4x4 transform -> ``((x, y, z), (qx, qy, qz, qw))``."""
    m = np.asarray(T, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transform, got {m.shape}")
    t = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
    return t, matrix_to_quaternion(m[:3, :3])


def ros_pose_to_matrix(pose: Any) -> FloatArray:
    """``geometry_msgs/Pose`` (or any object with ``position``/``orientation``) -> 4x4."""
    p, q = pose.position, pose.orientation
    return pose_to_matrix((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))


def ros_transform_to_matrix(transform: Any) -> FloatArray:
    """``geometry_msgs/Transform`` (``translation``/``rotation``) -> 4x4."""
    t, q = transform.translation, transform.rotation
    return pose_to_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


def pose_fields(T: FloatArray) -> dict[str, dict[str, float]]:
    """4x4 -> ``geometry_msgs/Pose`` field dict."""
    (x, y, z), (qx, qy, qz, qw) = matrix_to_pose(T)
    return {
        "position": {"x": x, "y": y, "z": z},
        "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
    }


# ROS optical frame convention (z forward, x right, y down) vs body frame (x forward,
# y left, z up): p_body = R_BODY_OPTICAL @ p_optical.
R_BODY_OPTICAL: FloatArray = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
)


# --- GPS ----------------------------------------------------------------------------

_WGS84_A = 6378137.0
_WGS84_E2 = 6.69437999014e-3


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, alt: float) -> FloatArray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = _WGS84_A / math.sqrt(1 - _WGS84_E2 * math.sin(lat) ** 2)
    return np.array(
        [
            (n + alt) * math.cos(lat) * math.cos(lon),
            (n + alt) * math.cos(lat) * math.sin(lon),
            (n * (1 - _WGS84_E2) + alt) * math.sin(lat),
        ],
        dtype=np.float64,
    )


def geodetic_to_enu(
    lat: float,
    lon: float,
    alt: float,
    origin_lat: float,
    origin_lon: float,
    origin_alt: float = 0.0,
) -> FloatArray:
    """WGS84 latitude/longitude/altitude -> local East-North-Up metres around an origin
    (e.g. ``spatial.geo_origin``)."""
    d = _geodetic_to_ecef(lat, lon, alt) - _geodetic_to_ecef(origin_lat, origin_lon, origin_alt)
    la, lo = math.radians(origin_lat), math.radians(origin_lon)
    R = np.array(
        [
            [-math.sin(lo), math.cos(lo), 0.0],
            [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
            [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)],
        ],
        dtype=np.float64,
    )
    enu: FloatArray = R @ d
    return enu


# --- pose buffer --------------------------------------------------------------------


class PoseBuffer:
    """A ``PoseSource`` fed by ROS callbacks (odometry, tf, GPS).

    Keeps the last ``maxlen`` poses and returns the one closest in time to the query,
    or None when the closest is further than ``max_dt_s`` away.
    """

    def __init__(self, frame_id: str = "map", max_dt_s: float = 0.2, maxlen: int = 200) -> None:
        self._frame_id = frame_id
        self.max_dt_s = max_dt_s
        self._poses: deque[Pose] = deque(maxlen=maxlen)

    @property
    def frame_id(self) -> str:
        return self._frame_id

    def __len__(self) -> int:
        return len(self._poses)

    def add(self, pose: Pose) -> None:
        if self._poses and pose.timestamp < self._poses[-1].timestamp:
            # Out-of-order message: keep the buffer sorted.
            items = sorted([*self._poses, pose], key=lambda p: p.timestamp)
            self._poses.clear()
            self._poses.extend(items[-(self._poses.maxlen or len(items)) :])
        else:
            self._poses.append(pose)

    def add_matrix(self, timestamp: float, T_world_cam: FloatArray) -> None:
        self.add(Pose(timestamp=timestamp, T_world_cam=T_world_cam, frame_id=self._frame_id))

    def pose_at(self, timestamp: float) -> Pose | None:
        if not self._poses:
            return None
        times = [p.timestamp for p in self._poses]
        i = bisect_left(times, timestamp)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(times)]
        best = min(candidates, key=lambda j: abs(times[j] - timestamp))
        if abs(times[best] - timestamp) > self.max_dt_s:
            return None
        return self._poses[best]


# --- images -------------------------------------------------------------------------


def camera_info_to_intrinsics(k: Sequence[float], width: int, height: int) -> CameraIntrinsics:
    """``sensor_msgs/CameraInfo`` ``k`` (row-major 3x3) + size -> ``CameraIntrinsics``."""
    if len(k) != 9:
        raise ValueError(f"K must have 9 elements, got {len(k)}")
    return CameraIntrinsics(
        fx=float(k[0]), fy=float(k[4]), cx=float(k[2]), cy=float(k[5]), width=width, height=height
    )


def image_to_bgr(
    data: bytes | bytearray | memoryview | Sequence[int],
    width: int,
    height: int,
    encoding: str,
    step: int | None = None,
) -> ImageArray:
    """Raw ``sensor_msgs/Image`` buffer -> BGR ``uint8`` ``(H, W, 3)`` without cv_bridge.

    Supports ``bgr8``, ``rgb8``, ``bgra8``, ``rgba8`` and ``mono8``.
    """
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}
    enc = encoding.lower()
    if enc not in channels:
        raise ValueError(f"unsupported image encoding {encoding!r}; supported: {list(channels)}")
    c = channels[enc]
    row = width * c
    step = step or row
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(f"image buffer too small: {buf.size} < {step * height}")
    img = buf[: step * height].reshape(height, step)[:, :row].reshape(height, width, c)
    if enc == "mono8":
        out = np.repeat(img, 3, axis=2)
    elif enc in ("rgb8", "rgba8"):
        out = img[:, :, 2::-1]
    else:
        out = img[:, :, :3]
    result: ImageArray = np.ascontiguousarray(out)
    return result


# --- identities ---------------------------------------------------------------------


def observation_to_fields(obs: IdentityObservation) -> dict[str, Any]:
    """``IdentityObservation`` -> ``recognar_msgs/Identity`` field dict."""
    pos = obs.world_position
    has_pos = pos is not None
    keys = list(obs.evidence)
    return {
        "gid": obs.gid,
        "cls": obs.cls,
        "domain": obs.domain.value,
        "mobility": obs.mobility.value,
        "camera_id": obs.camera_id,
        "track_id": NO_TRACK_ID if obs.track_id is None else int(obs.track_id),
        "label": obs.label or "",
        "confidence": float(obs.confidence),
        "bbox_xyxy": [float(v) for v in obs.bbox_xyxy],
        "stamp": stamp_fields(obs.timestamp),
        "first_seen": stamp_fields(obs.first_seen),
        "last_seen": stamp_fields(obs.last_seen),
        "is_new": bool(obs.is_new),
        "is_enrolled": bool(obs.is_enrolled),
        "has_world_position": has_pos,
        "world_position": (
            {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}
            if pos is not None
            else {"x": 0.0, "y": 0.0, "z": 0.0}
        ),
        "state": obs.state.value if obs.state is not None else "",
        "evidence_keys": keys,
        "evidence_values": [float(obs.evidence[k]) for k in keys],
    }


def _get(source: Any, name: str) -> Any:
    return source[name] if isinstance(source, Mapping) else getattr(source, name)


def _seconds(value: Any) -> float:
    return stamp_to_seconds(int(_get(value, "sec")), int(_get(value, "nanosec")))


def fields_to_observation(msg: Any) -> IdentityObservation:
    """``recognar_msgs/Identity`` message (or its field dict) -> ``IdentityObservation``.

    Times go through ``builtin_interfaces/Time`` (nanosecond resolution), so the round
    trip is exact to 1 ns; ``bbox``/``confidence``/evidence are ``float32`` in the message.
    """
    track_id = int(_get(msg, "track_id"))
    world_position = None
    if bool(_get(msg, "has_world_position")):
        p = _get(msg, "world_position")
        world_position = np.array(
            [float(_get(p, "x")), float(_get(p, "y")), float(_get(p, "z"))], dtype=np.float64
        )
    state = str(_get(msg, "state"))
    label = str(_get(msg, "label"))
    keys = list(_get(msg, "evidence_keys"))
    values = list(_get(msg, "evidence_values"))
    if len(keys) != len(values):
        raise ValueError("evidence_keys and evidence_values differ in length")
    return IdentityObservation(
        gid=str(_get(msg, "gid")),
        cls=str(_get(msg, "cls")),
        domain=Domain(str(_get(msg, "domain"))),
        mobility=Mobility(str(_get(msg, "mobility"))),
        bbox_xyxy=np.array([float(v) for v in _get(msg, "bbox_xyxy")], dtype=np.float64),
        confidence=min(1.0, max(0.0, float(_get(msg, "confidence")))),
        timestamp=_seconds(_get(msg, "stamp")),
        first_seen=_seconds(_get(msg, "first_seen")),
        last_seen=_seconds(_get(msg, "last_seen")),
        camera_id=str(_get(msg, "camera_id")),
        track_id=None if track_id == NO_TRACK_ID else track_id,
        label=label or None,
        is_new=bool(_get(msg, "is_new")),
        is_enrolled=bool(_get(msg, "is_enrolled")),
        world_position=world_position,
        state=LandmarkState(state) if state else None,
        evidence={str(k): float(v) for k, v in zip(keys, values, strict=True)},
    )


def event_to_fields(event: IdentityEvent, frame_id: str = "map") -> dict[str, Any]:
    """``IdentityEvent`` -> ``recognar_msgs/IdentityEvent`` field dict."""
    return {
        "header": {"stamp": stamp_fields(event.timestamp), "frame_id": frame_id},
        "type": event.type.value,
        "identity": observation_to_fields(event.observation),
    }


def fields_to_event(msg: Any) -> IdentityEvent:
    header = _get(msg, "header")
    return IdentityEvent(
        type=EventType(str(_get(msg, "type"))),
        observation=fields_to_observation(_get(msg, "identity")),
        timestamp=_seconds(_get(header, "stamp")),
    )


VISIBLE_EVENT_TYPES = frozenset(
    {
        EventType.NEW_IDENTITY,
        EventType.UPDATED,
        EventType.REAPPEARED,
        EventType.ENROLLED_MATCH,
        EventType.UNKNOWN_PRESENT,
    }
)


def visible_observations(events: Sequence[IdentityEvent]) -> list[IdentityObservation]:
    """Observations visible in a batch of events: one per gid (latest wins), order of
    first appearance. LOST and STATE_CHANGED events are not visible observations."""
    by_gid: dict[str, IdentityObservation] = {}
    for ev in events:
        if ev.type in VISIBLE_EVENT_TYPES:
            by_gid[ev.observation.gid] = ev.observation
    return list(by_gid.values())


def identity_array_fields(
    observations: Sequence[IdentityObservation], timestamp: float, frame_id: str = "map"
) -> dict[str, Any]:
    """``recognar_msgs/IdentityArray`` field dict (identities as field dicts)."""
    return {
        "header": {"stamp": stamp_fields(timestamp), "frame_id": frame_id},
        "identities": [observation_to_fields(o) for o in observations],
    }


def apply_fields(msg: Any, fields: Mapping[str, Any]) -> Any:
    """Set ``fields`` on a ROS message (or any object) recursively and return it.

    Nested dicts are applied to the existing sub-message (``msg.header.stamp`` ...).
    Lists of messages must be built by the caller (see ``ros2.Ros2Sink``).
    """
    for name, value in fields.items():
        if isinstance(value, Mapping):
            apply_fields(getattr(msg, name), value)
        else:
            setattr(msg, name, value)
    return msg
