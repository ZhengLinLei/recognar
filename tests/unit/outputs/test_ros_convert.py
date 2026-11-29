from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink, PoseSource
from recognar.core.types import (
    Domain,
    EventType,
    IdentityEvent,
    IdentityObservation,
    LandmarkState,
    Mobility,
    Pose,
)
from recognar.outputs import ros_convert as rc
from recognar.outputs.registry import build_sink
from recognar.outputs.ros2 import Ros2Sink


def _obs(**kw: Any) -> IdentityObservation:
    base: dict[str, Any] = {
        "gid": "lmk-0123",
        "cls": "fire",
        "domain": Domain.OBJECT,
        "mobility": Mobility.SEMI_STATIC,
        "bbox_xyxy": np.array([10.0, 20.5, 30.25, 40.0]),
        "confidence": 0.75,
        "timestamp": 1700000000.123456789,
        "first_seen": 1699999990.5,
        "last_seen": 1700000000.123456789,
        "camera_id": "front",
        "track_id": 7,
        "label": "kitchen fire",
        "is_new": True,
        "is_enrolled": False,
        "world_position": np.array([1.5, -2.0, 0.25]),
        "state": LandmarkState.ACTIVE,
        "evidence": {"spatial": 0.5, "detector": 0.25},
    }
    base.update(kw)
    return IdentityObservation(**base)


# --- time ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.0, 1.5, 1700000000.123456789, -0.25, 12.999999999])
def test_stamp_round_trip(t: float) -> None:
    sec, nanosec = rc.seconds_to_stamp(t)
    assert 0 <= nanosec < 1_000_000_000
    assert rc.stamp_to_seconds(sec, nanosec) == pytest.approx(t, abs=1e-6)


def test_stamp_examples() -> None:
    assert rc.seconds_to_stamp(1.5) == (1, 500_000_000)
    assert rc.seconds_to_stamp(-0.25) == (-1, 750_000_000)
    assert rc.seconds_to_stamp(2.9999999999) == (3, 0)
    assert rc.msg_stamp_to_seconds(SimpleNamespace(sec=3, nanosec=250_000_000)) == 3.25


# --- poses --------------------------------------------------------------------------


def _random_transform(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    return rc.pose_to_matrix(rng.standard_normal(3), q)


def test_quaternion_matrix_round_trip() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        T = _random_transform(rng)
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(R) == pytest.approx(1.0)
        t, q = rc.matrix_to_pose(T)
        assert q[3] >= 0
        assert np.allclose(rc.pose_to_matrix(t, q), T, atol=1e-9)


def test_known_rotation() -> None:
    # 90 degrees about z: x axis -> y axis.
    s = math.sqrt(0.5)
    T = rc.pose_to_matrix((1.0, 2.0, 3.0), (0.0, 0.0, s, s))
    assert np.allclose(T[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert np.allclose(T[:3, 3], [1.0, 2.0, 3.0])
    # Rotations of 180 degrees exercise the non-positive-trace branches.
    for axis in np.eye(3):
        R = 2 * np.outer(axis, axis) - np.eye(3)
        q = rc.matrix_to_quaternion(R)
        assert np.allclose(rc.quaternion_to_matrix(*q), R, atol=1e-9)


def test_ros_message_poses() -> None:
    v = SimpleNamespace
    pose = v(position=v(x=1.0, y=2.0, z=3.0), orientation=v(x=0.0, y=0.0, z=0.0, w=1.0))
    assert np.allclose(rc.ros_pose_to_matrix(pose)[:3, 3], [1, 2, 3])
    tf = v(translation=v(x=1.0, y=0.0, z=0.0), rotation=v(x=0.0, y=0.0, z=0.0, w=2.0))
    assert np.allclose(
        rc.ros_transform_to_matrix(tf), np.array(rc.pose_to_matrix((1, 0, 0), (0, 0, 0, 1)))
    )
    fields = rc.pose_fields(np.eye(4))
    assert fields["orientation"] == {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
    with pytest.raises(ValueError, match="quaternion"):
        rc.quaternion_to_matrix(0, 0, 0, 0)
    with pytest.raises(ValueError, match="4x4"):
        rc.matrix_to_pose(np.eye(3))


def test_optical_frame_rotation() -> None:
    # Optical z (forward) is body x; optical x (right) is body -y; optical y (down) is -z.
    assert np.allclose(rc.R_BODY_OPTICAL @ [0, 0, 1], [1, 0, 0])
    assert np.allclose(rc.R_BODY_OPTICAL @ [1, 0, 0], [0, -1, 0])
    assert np.allclose(rc.R_BODY_OPTICAL @ [0, 1, 0], [0, 0, -1])


def test_geodetic_to_enu() -> None:
    lat0, lon0 = 40.0, -3.0
    assert np.allclose(rc.geodetic_to_enu(lat0, lon0, 10.0, lat0, lon0, 10.0), 0, atol=1e-6)
    north = rc.geodetic_to_enu(lat0 + 0.001, lon0, 0.0, lat0, lon0)
    assert north[1] == pytest.approx(111.0, rel=0.01)
    assert abs(north[0]) < 0.01
    east = rc.geodetic_to_enu(lat0, lon0 + 0.001, 0.0, lat0, lon0)
    assert east[0] == pytest.approx(111.32 * math.cos(math.radians(lat0)), rel=0.01)
    up = rc.geodetic_to_enu(lat0, lon0, 5.0, lat0, lon0)
    assert up[2] == pytest.approx(5.0, abs=1e-6)


def test_pose_buffer() -> None:
    buf = rc.PoseBuffer(frame_id="odom", max_dt_s=0.1, maxlen=3)
    assert isinstance(buf, PoseSource)
    assert buf.pose_at(0.0) is None
    for t in (1.0, 2.0, 1.5):  # out of order
        T = np.eye(4)
        T[0, 3] = t
        buf.add_matrix(t, T)
    pose = buf.pose_at(1.55)
    assert pose is not None
    assert pose.translation[0] == 1.5
    assert pose.frame_id == "odom"
    assert buf.pose_at(1.75) is None  # 0.25 s from the nearest pose
    buf.add(Pose(timestamp=3.0, T_world_cam=np.eye(4)))
    assert len(buf) == 3
    assert buf.pose_at(1.0) is None  # evicted


# --- images -------------------------------------------------------------------------


def test_image_to_bgr() -> None:
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # pure red
    bgr = rc.image_to_bgr(rgb.tobytes(), 3, 2, "rgb8")
    assert bgr.shape == (2, 3, 3)
    assert bgr[0, 0].tolist() == [0, 0, 255]

    padded = np.zeros((2, 12), dtype=np.uint8)  # step 12 > 3 * 3
    padded[:, :9] = 7
    assert (
        rc.image_to_bgr(padded.tobytes(), 3, 2, "bgr8", step=12).tolist()
        == np.full((2, 3, 3), 7).tolist()
    )

    mono = rc.image_to_bgr(bytes([1, 2, 3, 4]), 2, 2, "mono8")
    assert mono[1, 1].tolist() == [4, 4, 4]
    rgba = rc.image_to_bgr(bytes([1, 2, 3, 4]), 1, 1, "rgba8")
    assert rgba[0, 0].tolist() == [3, 2, 1]
    assert rc.image_to_bgr(bytes([1, 2, 3, 4]), 1, 1, "bgra8")[0, 0].tolist() == [1, 2, 3]

    with pytest.raises(ValueError, match="encoding"):
        rc.image_to_bgr(b"", 1, 1, "16UC1")
    with pytest.raises(ValueError, match="too small"):
        rc.image_to_bgr(b"\x00", 2, 2, "bgr8")


def test_camera_info_to_intrinsics() -> None:
    k = [500.0, 0.0, 320.0, 0.0, 510.0, 240.0, 0.0, 0.0, 1.0]
    intr = rc.camera_info_to_intrinsics(k, 640, 480)
    assert (intr.fx, intr.fy, intr.cx, intr.cy) == (500.0, 510.0, 320.0, 240.0)
    with pytest.raises(ValueError, match="9"):
        rc.camera_info_to_intrinsics(k[:4], 640, 480)


# --- identities ---------------------------------------------------------------------


def test_observation_fields_round_trip() -> None:
    obs = _obs()
    fields = rc.observation_to_fields(obs)
    assert fields["track_id"] == 7
    assert fields["state"] == "active"
    assert fields["has_world_position"] is True
    assert fields["evidence_keys"] == ["spatial", "detector"]
    back = rc.fields_to_observation(fields)
    assert back.gid == obs.gid
    assert back.domain is Domain.OBJECT
    assert back.mobility is Mobility.SEMI_STATIC
    assert back.state is LandmarkState.ACTIVE
    assert back.timestamp == pytest.approx(obs.timestamp, abs=1e-6)
    assert back.first_seen == pytest.approx(obs.first_seen, abs=1e-6)
    assert np.allclose(back.bbox_xyxy, obs.bbox_xyxy)
    assert back.world_position is not None
    assert np.allclose(back.world_position, [1.5, -2.0, 0.25])
    assert back.evidence == obs.evidence
    assert back.label == "kitchen fire"


def test_observation_fields_optional_values() -> None:
    obs = _obs(
        track_id=None,
        label=None,
        world_position=None,
        state=None,
        evidence={},
        mobility=Mobility.DYNAMIC,
        domain=Domain.PERSON,
    )
    fields = rc.observation_to_fields(obs)
    assert fields["track_id"] == rc.NO_TRACK_ID
    assert fields["label"] == ""
    assert fields["state"] == ""
    assert fields["has_world_position"] is False
    back = rc.fields_to_observation(fields)
    assert back.track_id is None
    assert back.label is None
    assert back.world_position is None
    assert back.state is None
    assert back.evidence == {}


def test_fields_from_message_like_objects_and_float32_clamp() -> None:
    fields = rc.observation_to_fields(_obs(confidence=1.0))
    msg = _to_namespace(fields)
    msg.confidence = np.float32(1.0000001)  # float32 rounding must not break validation
    back = rc.fields_to_observation(msg)
    assert back.confidence == 1.0
    msg.evidence_values = [1.0]
    with pytest.raises(ValueError, match="evidence"):
        rc.fields_to_observation(msg)


def test_event_fields_round_trip() -> None:
    ev = IdentityEvent(EventType.STATE_CHANGED, _obs(state=LandmarkState.GONE), 1700000001.0)
    fields = rc.event_to_fields(ev, frame_id="map")
    assert fields["header"]["frame_id"] == "map"
    assert fields["type"] == "state_changed"
    back = rc.fields_to_event(fields)
    assert back.type is EventType.STATE_CHANGED
    assert back.timestamp == 1700000001.0
    assert back.observation.state is LandmarkState.GONE


def test_visible_observations_and_array() -> None:
    a1, a2, b = _obs(gid="per-a"), _obs(gid="per-a", confidence=0.9), _obs(gid="per-b")
    events = [
        IdentityEvent(EventType.NEW_IDENTITY, a1, 1.0),
        IdentityEvent(EventType.UNKNOWN_PRESENT, a2, 1.0),
        IdentityEvent(EventType.LOST, b, 1.0),
        IdentityEvent(EventType.STATE_CHANGED, b, 1.0),
    ]
    visible = rc.visible_observations(events)
    assert [o.gid for o in visible] == ["per-a"]
    assert visible[0].confidence == 0.9
    arr = rc.identity_array_fields(visible, 1.0, "odom")
    assert arr["header"] == {"stamp": {"sec": 1, "nanosec": 0}, "frame_id": "odom"}
    assert len(arr["identities"]) == 1


def test_apply_fields_nested() -> None:
    msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace()), type="")
    rc.apply_fields(msg, {"header": {"stamp": {"sec": 1, "nanosec": 2}, "frame_id": "m"}})
    assert msg.header.stamp.sec == 1
    assert msg.header.frame_id == "m"


# --- Ros2Sink with fake rclpy-like objects --------------------------------------------


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in value.items()})
    return value


def _stamp() -> SimpleNamespace:
    return SimpleNamespace(sec=0, nanosec=0)


def _header() -> SimpleNamespace:
    return SimpleNamespace(stamp=_stamp(), frame_id="")


class FakeMsgs:
    """Stand-ins for the generated ``recognar_msgs.msg`` classes (default sub-messages)."""

    @staticmethod
    def Identity() -> SimpleNamespace:  # noqa: N802  (mirrors the ROS class name)
        return SimpleNamespace(
            stamp=_stamp(),
            first_seen=_stamp(),
            last_seen=_stamp(),
            world_position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )

    @staticmethod
    def IdentityEvent() -> SimpleNamespace:  # noqa: N802
        return SimpleNamespace(header=_header(), type="", identity=None)

    @staticmethod
    def IdentityArray() -> SimpleNamespace:  # noqa: N802
        return SimpleNamespace(header=_header(), identities=[])


class FakePublisher:
    def __init__(self, topic: str) -> None:
        self.topic = topic
        self.messages: list[Any] = []

    def publish(self, msg: Any) -> None:
        self.messages.append(msg)


class FakeNode:
    def __init__(self) -> None:
        self.publishers: dict[str, FakePublisher] = {}
        self.destroyed: list[str] = []

    def create_publisher(self, msg_type: Any, topic: str, depth: int) -> FakePublisher:
        self.publishers[topic] = FakePublisher(topic)
        return self.publishers[topic]

    def destroy_publisher(self, pub: FakePublisher) -> None:
        self.destroyed.append(pub.topic)


def test_ros2_sink_with_fake_node() -> None:
    node = FakeNode()
    sink = Ros2Sink(node=node, frame_id="map", msg_module=FakeMsgs)
    assert isinstance(sink, OutputSink)
    ev_new = IdentityEvent(EventType.NEW_IDENTITY, _obs(gid="per-a"), 5.5)
    ev_lost = IdentityEvent(EventType.LOST, _obs(gid="per-b"), 5.5)
    sink.publish([ev_new, ev_lost])

    events = node.publishers["recognar/events"].messages
    assert [m.type for m in events] == ["new_identity", "lost"]
    assert events[0].header.frame_id == "map"
    assert (events[0].header.stamp.sec, events[0].header.stamp.nanosec) == (5, 500_000_000)
    assert rc.fields_to_event(events[0]).observation.gid == "per-a"

    arrays = node.publishers["recognar/identities"].messages
    assert len(arrays) == 1
    assert [i.gid for i in arrays[0].identities] == ["per-a"]

    sink.publish_identities([], 6.0)
    assert arrays[-1].identities == []
    assert arrays[-1].header.stamp.sec == 6

    sink.close()
    sink.close()
    assert sorted(node.destroyed) == ["recognar/events", "recognar/identities"]
    sink.publish([ev_new])
    assert len(events) == 2


def test_ros2_sink_without_ros_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rclpy", None)
    with pytest.raises(ImportError, match=r"ros2/README\.md"):
        build_sink(SinkConfig(type="ros2"))
