from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import GeoOrigin
from recognar.core.interfaces import PoseSource
from recognar.core.types import Pose
from recognar.sources.pose_gps import (
    EnuConverter,
    GpsPoseSource,
    ecef_to_geodetic,
    geodetic_to_ecef,
)
from recognar.sources.pose_list import (
    R_BASE_OPTICAL,
    ListPoseSource,
    make_transform,
    matrix_to_quat,
    optical_extrinsic,
    quat_to_matrix,
    rpy_to_matrix,
    slerp,
)
from recognar.sources.pose_trajectory import TrajectoryPoseSource, read_tum, write_tum


def pose(t: float, xyz: tuple[float, float, float], yaw: float, anchor: str | None = None) -> Pose:
    return Pose(t, make_transform(rpy_to_matrix(0, 0, yaw), xyz), anchor=anchor)


def yaw_of(T: np.ndarray) -> float:
    return math.atan2(T[1, 0], T[0, 0])


def test_quaternion_roundtrip_and_slerp() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = rpy_to_matrix(*rng.uniform(-3, 3, 3))
        np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-9)
    q0 = matrix_to_quat(rpy_to_matrix(0, 0, 0.0))
    q1 = matrix_to_quat(rpy_to_matrix(0, 0, 1.0))
    assert yaw_of(quat_to_matrix(slerp(q0, q1, 0.25))) == pytest.approx(0.25)
    # Shortest path across +-pi.
    qa = matrix_to_quat(rpy_to_matrix(0, 0, 3.0))
    qb = matrix_to_quat(rpy_to_matrix(0, 0, -3.0))
    assert abs(yaw_of(quat_to_matrix(slerp(qa, qb, 0.5)))) == pytest.approx(math.pi, abs=1e-6)


def test_list_source_interpolation_range_and_gaps() -> None:
    src = ListPoseSource(
        [pose(0.0, (0, 0, 0), 0.0, "a"), pose(1.0, (2, 0, 0), 1.0, "b"), pose(5.0, (4, 0, 0), 1.0)],
        max_gap_s=2.0,
    )
    assert isinstance(src, PoseSource)
    p = src.pose_at(0.25)
    assert p is not None and p.timestamp == 0.25
    np.testing.assert_allclose(p.translation, [0.5, 0, 0])
    assert yaw_of(p.T_world_cam) == pytest.approx(0.25)
    assert p.anchor == "a" and src.pose_at(0.75).anchor == "b"  # type: ignore[union-attr]
    assert src.pose_at(-0.1) is None and src.pose_at(5.1) is None
    assert src.pose_at(3.0) is None  # 4 s gap > max_gap_s
    exact = src.pose_at(5.0)
    assert exact is not None
    np.testing.assert_allclose(exact.translation, [4, 0, 0])
    tol = ListPoseSource([pose(0.0, (0, 0, 0), 0.0)], tolerance_s=0.1)
    assert tol.pose_at(0.05) is not None and tol.pose_at(0.2) is None


def test_streaming_out_of_order_and_max_size() -> None:
    src = ListPoseSource(max_size=3)
    assert src.pose_at(0.0) is None
    for t in [2.0, 0.0, 1.0, 3.0]:
        src.add(pose(t, (t, 0, 0), 0.0))
    assert len(src) == 3 and src.time_range == (1.0, 3.0)
    p = src.pose_at(1.5)
    assert p is not None
    np.testing.assert_allclose(p.translation, [1.5, 0, 0])


def test_extrinsic_applied_after_interpolation() -> None:
    T_base_cam = optical_extrinsic((0.5, 0.0, 1.0))
    src = ListPoseSource(
        [pose(0.0, (0, 0, 0), 0.0), pose(1.0, (0, 0, 0), math.pi / 2)], T_base_cam=T_base_cam
    )
    p = src.pose_at(1.0)
    assert p is not None
    # Base turned 90 deg left: the camera (0.5 m forward) is at +y and looks along +y.
    np.testing.assert_allclose(p.translation, [0, 0.5, 1.0], atol=1e-9)
    np.testing.assert_allclose(p.rotation[:, 2], [0, 1, 0], atol=1e-9)
    mid = src.pose_at(0.5)
    assert mid is not None
    np.testing.assert_allclose(np.linalg.norm(mid.translation[:2]), 0.5, atol=1e-9)
    # Optical axes: camera z = base x, camera x = -base y, camera y = -base z.
    np.testing.assert_allclose(R_BASE_OPTICAL @ [0, 0, 1], [1, 0, 0])


def test_tum_roundtrip(tmp_path: Path) -> None:
    poses = [pose(10.0 + i, (i, 2 * i, 0.5), 0.3 * i) for i in range(5)]
    path = tmp_path / "traj.txt"
    write_tum(path, poses)
    src = TrajectoryPoseSource(path)
    for p in poses:
        q = src.pose_at(p.timestamp)
        assert q is not None
        np.testing.assert_allclose(q.T_world_cam, p.T_world_cam, atol=1e-6)
    mid = src.pose_at(11.5)
    assert mid is not None
    assert yaw_of(mid.T_world_cam) == pytest.approx(0.45, abs=1e-6)
    assert read_tum(["# c", "", "1,0,0,0,0,0,0,1"])[0].timestamp == 1.0
    with pytest.raises(ValueError, match="line 1"):
        read_tum(["1 2 3"])


def test_geodetic_ecef_enu() -> None:
    np.testing.assert_allclose(geodetic_to_ecef(0, 0, 0), [6378137.0, 0, 0])
    np.testing.assert_allclose(geodetic_to_ecef(90, 0, 0)[2], 6356752.314245, atol=1e-3)
    lat, lon, alt = ecef_to_geodetic(geodetic_to_ecef(40.4168, -3.7038, 667.0))
    assert (lat, lon, alt) == pytest.approx((40.4168, -3.7038, 667.0), abs=1e-6)
    conv = EnuConverter(GeoOrigin(latitude=40.4168, longitude=-3.7038, altitude=667.0))
    np.testing.assert_allclose(conv.to_enu(40.4168, -3.7038, 667.0), 0, atol=1e-6)
    north = conv.to_enu(40.4168 + 0.001, -3.7038, 667.0)
    assert north[1] == pytest.approx(111.03, abs=0.1) and abs(north[0]) < 1e-3
    east = conv.to_enu(40.4168, -3.7038 + 0.001, 667.0)
    assert east[0] == pytest.approx(84.8, abs=0.2) and abs(east[1]) < 0.01
    assert conv.to_enu(40.4168, -3.7038, 677.0)[2] == pytest.approx(10.0, abs=1e-6)
    back = conv.to_geodetic(np.array([100.0, -50.0, 3.0]))
    np.testing.assert_allclose(conv.to_enu(*back), [100.0, -50.0, 3.0], atol=1e-6)


def test_gps_csv_source(tmp_path: Path) -> None:
    path = tmp_path / "gps.csv"
    path.write_text(
        "Timestamp,Latitude,Longitude,Altitude,Heading,Pitch\n"
        "0.0,40.0,-3.0,100.0,0,0\n"
        "1.0,40.0001,-3.0,100.0,90,0\n"
        "2.0,40.0002,-3.0,100.0,90,10\n",
        encoding="utf-8",
    )
    origin = GeoOrigin(latitude=40.0, longitude=-3.0, altitude=100.0)
    src = GpsPoseSource(path, origin)
    assert src.frame_id == "enu" and src.origin == origin
    p0, p1 = src.pose_at(0.0), src.pose_at(1.0)
    assert p0 is not None and p1 is not None
    np.testing.assert_allclose(p0.translation, 0, atol=1e-6)
    assert p1.translation[1] == pytest.approx(11.1, abs=0.05)
    # Heading 0 (north) -> body x along ENU +y; heading 90 (east) -> along +x.
    np.testing.assert_allclose(p0.rotation[:, 0], [0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(p1.rotation[:, 0], [1, 0, 0], atol=1e-9)
    p2 = src.pose_at(2.0)
    assert p2 is not None and p2.rotation[2, 0] < 0  # positive pitch = nose down
    mid = src.pose_at(0.5)
    assert mid is not None
    assert yaw_of(mid.T_world_cam) == pytest.approx(math.radians(45), abs=1e-6)
    # Camera extrinsic and first-fix origin.
    cam = GpsPoseSource(path, T_body_cam=optical_extrinsic())
    assert cam.origin is not None and cam.origin.latitude == 40.0
    pc = cam.pose_at(0.0)
    assert pc is not None
    np.testing.assert_allclose(pc.rotation[:, 2], [0, 1, 0], atol=1e-9)  # looks north
    bad = tmp_path / "bad.csv"
    bad.write_text("t,lat,lon\n0,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="heading or yaw"):
        GpsPoseSource(bad)
