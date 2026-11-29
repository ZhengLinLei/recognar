from __future__ import annotations

import numpy as np
import pytest

from recognar.core.config import DepthSource, SpatialConfig
from recognar.core.types import CameraIntrinsics, Detection, Frame, Pose
from recognar.spatial.geometry import (
    ProjectionSettings,
    SpatialProjector,
    TriangulationAccumulator,
    look_at,
    project_ground_plane,
    project_sensor,
    project_to_pixel,
    robust_depth,
    to_camera,
)

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


def det_at(px: tuple[float, float], half: float = 10.0, track: int | None = 1) -> Detection:
    u, v = px
    return Detection(np.array([u - half, v - half, u + half, v + half]), "rack", 0.9, track)


def pixel_of(pose: Pose, p: np.ndarray) -> tuple[float, float]:
    px = project_to_pixel(to_camera(pose, p), K)
    assert px is not None
    return px


def test_look_at_convention() -> None:
    T = look_at([0, 0, 1], [5, 0, 1])
    pose = Pose(0.0, T)
    # Straight ahead -> principal point; a point to the left (+y world) -> u < cx;
    # a point above -> v < cy.
    assert pixel_of(pose, np.array([5.0, 0, 1])) == pytest.approx((320, 240))
    assert pixel_of(pose, np.array([5.0, 1, 1]))[0] < 320
    assert pixel_of(pose, np.array([5.0, 0, 2]))[1] < 240


def test_robust_depth_ignores_invalid_and_outliers() -> None:
    depth = np.full((480, 640), 4.0)
    depth[200:210, :] = 0.0
    depth[230:232, :] = np.nan
    depth[250, 300:340] = 50.0
    est = robust_depth(det_at((320, 240), 40), depth)
    assert est is not None
    assert est[0] == pytest.approx(4.0)
    assert robust_depth(det_at((320, 240)), np.zeros((480, 640))) is None


def test_sensor_projection_and_covariance_grows_with_range() -> None:
    pose = Pose(0.0, look_at([1, 2, 1.5], [10, 2, 1.5]))
    target = np.array([6.0, 1.0, 2.0])
    p_cam = to_camera(pose, target)
    depth = np.full((480, 640), p_cam[2])
    frame = Frame(np.zeros((480, 640, 3), np.uint8), 0.0, intrinsics=K, depth=depth)
    out = project_sensor(det_at(pixel_of(pose, target)), frame, pose)
    assert out is not None and out.method is DepthSource.SENSOR
    np.testing.assert_allclose(out.position, target, atol=1e-6)
    far = Frame(frame.image, 0.0, intrinsics=K, depth=depth * 3)
    out_far = project_sensor(det_at(pixel_of(pose, target)), far, pose)
    assert out_far is not None
    assert np.trace(out_far.covariance) > 4 * np.trace(out.covariance)


def test_ground_plane_pose_height_and_config_fallback() -> None:
    T = look_at([0, 0, 1.2], [6, 0, 0])
    pose = Pose(0.0, T)
    foot = np.array([4.0, 0.5, 0.0])
    u, v = pixel_of(pose, foot)
    det = Detection(np.array([u - 15, v - 40, u + 15, v]), "fire", 0.8)
    out = project_ground_plane(det, K, pose)
    assert out is not None and out.method is DepthSource.GROUND_PLANE
    np.testing.assert_allclose(out.position, foot, atol=1e-6)
    # 2D odometry: z = 0 in the pose -> needs camera_height_m.
    T2 = T.copy()
    T2[2, 3] = 0.0
    pose2 = Pose(0.0, T2)
    assert project_ground_plane(det, K, pose2) is None
    out2 = project_ground_plane(det, K, pose2, camera_height_m=1.2)
    assert out2 is not None
    np.testing.assert_allclose(out2.position[:2], foot[:2], atol=1e-6)
    # Ray above the horizon -> no intersection.
    up = Detection(np.array([300, 0, 340, 100]), "fire", 0.8)
    assert project_ground_plane(up, K, pose) is None
    # Farther point -> larger covariance.
    far = np.array([12.0, 0.5, 0.0])
    uf, vf = pixel_of(pose, far)
    out_far = project_ground_plane(
        Detection(np.array([uf - 5, vf - 10, uf + 5, vf]), "f", 0.8), K, pose
    )
    assert out_far is not None
    assert out_far.covariance[0, 0] > 4 * out.covariance[0, 0]


def test_triangulation_needs_parallax_then_converges() -> None:
    target = np.array([8.0, 1.0, 2.0])
    rng = np.random.default_rng(0)
    acc = TriangulationAccumulator(ProjectionSettings(min_parallax_deg=3.0))
    pose0 = Pose(0.0, look_at([0, 0, 1], target))
    acc.add(pixel_of(pose0, target), K, pose0)
    assert acc.estimate() is None  # one view
    acc.add(pixel_of(pose0, target), K, Pose(0.1, pose0.T_world_cam))  # no motion -> dropped
    assert len(acc) == 1
    for i in range(1, 12):
        pose = Pose(float(i), look_at([0, -0.3 * i, 1], target))
        u, v = pixel_of(pose, target)
        acc.add((u + rng.normal(0, 1.0), v + rng.normal(0, 1.0)), K, pose)
    assert acc.max_parallax_deg() > 3.0
    out = acc.estimate()
    assert out is not None and out.method is DepthSource.TRIANGULATION
    err = np.linalg.norm(out.position - target)
    assert err < 0.3
    # The reported covariance is consistent with the error (within ~4 sigma).
    assert err < 4 * np.sqrt(np.trace(out.covariance))


def test_projector_falls_back_in_configured_order() -> None:
    cfg = SpatialConfig(camera_height_m=1.0)
    proj = SpatialProjector(cfg)
    pose = Pose(0.0, look_at([0, 0, 1.0], [5, 0, 0]))
    foot = np.array([4.0, 0.0, 0.0])
    u, v = pixel_of(pose, foot)
    det = Detection(np.array([u - 10, v - 30, u + 10, v]), "fire", 0.9, track_id=3)
    frame = Frame(np.zeros((480, 640, 3), np.uint8), 0.0, intrinsics=K)
    out = proj.project(frame, pose, det)
    assert out is not None and out.method is DepthSource.GROUND_PLANE
    depth = np.full((480, 640), 3.0)
    frame_d = Frame(frame.image, 0.1, intrinsics=K, depth=depth)
    out = proj.project(frame_d, pose, det)
    assert out is not None and out.method is DepthSource.SENSOR
    no_intr = Frame(frame.image, 0.2)
    assert proj.project(no_intr, pose, det) is None
    assert len(proj.bank) == 1
    proj.reset()
    assert len(proj.bank) == 0
