from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import ClassPolicy, SpatialConfig
from recognar.core.ids import is_valid_gid
from recognar.core.interfaces import LandmarkMap
from recognar.core.types import CameraIntrinsics, LandmarkState, Mobility, Pose
from recognar.spatial.geometry import look_at
from recognar.spatial.landmark_map import SqliteLandmarkMap, radii_from_policies

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


def make_map(tmp_path: Path, **kw: object) -> SqliteLandmarkMap:
    cfg = SpatialConfig(map_path=tmp_path / "lm.db")
    return SqliteLandmarkMap(cfg, {"light": 1.5, "rack": 1.0}, **kw)  # type: ignore[arg-type]


def test_protocol_and_radii_helper(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    assert isinstance(m, LandmarkMap)
    pol = {
        "light": ClassPolicy(mobility=Mobility.STATIC, radius_m=2.0),
        "person": ClassPolicy(mobility=Mobility.DYNAMIC),
    }
    assert radii_from_policies(pol) == {"light": 2.0}


def test_associate_by_class_and_radius_euclidean(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    gid = m.upsert("rack", np.array([1.0, 0, 0]), 0.0)
    assert is_valid_gid(gid) and gid.startswith("lmk-")
    match = m.associate("rack", np.array([1.5, 0, 0]))
    assert match is not None and match.gid == gid
    assert match.distance == pytest.approx(0.5) and match.score == pytest.approx(0.5)
    assert m.associate("rack", np.array([2.2, 0, 0])) is None
    assert m.associate("light", np.array([1.0, 0, 0])) is None


def test_mahalanobis_gate_and_ranking(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    tight = np.eye(3) * 0.1**2
    a = m.upsert("light", np.array([0.0, 0, 0]), 0.0, covariance=tight)
    b = m.upsert("light", np.array([1.2, 0, 0]), 0.0, covariance=tight)
    # Euclidean-closer to a, but with an elongated covariance along x it is b by Mahalanobis?
    # Simple case: point at 0.55 is closer to a in both metrics.
    best = m.associate("light", np.array([0.55, 0, 0]), tight)
    assert best is not None and best.gid == a
    cands = m.candidates("light", np.array([0.65, 0, 0]), tight)
    assert [c.gid for c in cands] == [b, a]
    # 1.0 m away with 0.14 m combined sigma -> beyond the Mahalanobis gate, and beyond
    # half the radius (0.75 m) -> rejected even though within the 1.5 m radius.
    lone = m.upsert("light", np.array([10.0, 0, 0]), 0.0, covariance=tight)
    assert m.associate("light", np.array([11.0, 0, 0]), tight) is None
    # Within half the radius it is still accepted (over-confident covariance guard).
    near = m.associate("light", np.array([10.6, 0, 0]), tight)
    assert near is not None and near.gid == lone


def test_information_weighted_fusion(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    gid = m.upsert("rack", np.array([0.0, 0, 0]), 0.0, covariance=np.eye(3) * 0.04)
    m.upsert("rack", np.array([0.3, 0, 0]), 1.0, gid=gid, covariance=np.eye(3) * 0.04 / 3)
    lm = m.get(gid)
    assert lm is not None and lm.covariance is not None
    np.testing.assert_allclose(lm.position, [0.225, 0, 0], atol=1e-9)
    assert lm.covariance[0, 0] == pytest.approx(0.01)
    assert lm.num_observations == 2 and lm.last_seen == 1.0
    # Covariance floor (min_sigma_m = 0.1)
    for t in range(50):
        m.upsert("rack", np.array([0.2, 0, 0]), 2.0 + t, gid=gid, covariance=np.eye(3) * 1e-4)
    lm = m.get(gid)
    assert lm is not None and lm.covariance is not None
    assert np.min(np.linalg.eigvalsh(lm.covariance)) >= 0.01 - 1e-12
    with pytest.raises(ValueError):
        m.upsert("light", np.zeros(3), 0.0, gid=gid)


def test_persistence_across_restart(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    gid = m.upsert("rack", np.array([1.0, 2, 3]), 5.0, covariance=np.eye(3) * 0.05, anchor="n1")
    m.set_state(gid, LandmarkState.NOT_SEEN, 9.0)
    m.set_label(gid, "rack A")
    m.register_anchor("n1", np.eye(4))
    m.close()
    m2 = make_map(tmp_path)
    lm = m2.get(gid)
    assert lm is not None
    np.testing.assert_allclose(lm.position, [1, 2, 3])
    assert lm.state is LandmarkState.NOT_SEEN and lm.label == "rack A" and lm.anchor == "n1"
    assert lm.covariance is not None and m2.state_since(gid) == 9.0
    assert m2.anchor_pose("n1") is not None
    match = m2.associate("rack", np.array([1.1, 2, 3]))
    assert match is not None and match.gid == gid
    m2.delete(gid)
    m2.close()
    with make_map(tmp_path) as m3:
        assert m3.get(gid) is None and len(m3) == 0


def test_frame_mismatch_is_rejected(tmp_path: Path) -> None:
    make_map(tmp_path).close()
    with pytest.raises(ValueError):
        SqliteLandmarkMap(SpatialConfig(map_path=tmp_path / "lm.db", frame_id="enu"))


def test_in_view_range_and_fov(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    ahead = m.upsert("rack", np.array([5.0, 0, 1]), 0.0)
    behind = m.upsert("rack", np.array([-5.0, 0, 1]), 0.0)
    side = m.upsert("rack", np.array([1.0, 5, 1]), 0.0)
    far = m.upsert("rack", np.array([50.0, 0, 1]), 0.0)
    pose = Pose(0.0, look_at([0, 0, 1], [10, 0, 1]))
    assert {lm.gid for lm in m.in_view(pose, 30.0)} == {ahead, behind, side}
    assert {lm.gid for lm in m.in_view(pose, 30.0, intrinsics=K)} == {ahead}
    m.intrinsics = K
    assert {lm.gid for lm in m.in_view(pose, 100.0)} == {ahead, far}


def test_reanchor_moves_landmarks_with_their_anchor(tmp_path: Path) -> None:
    m = make_map(tmp_path)
    T_old = np.eye(4)
    T_old[:3, 3] = [10.0, 0, 0]
    a = m.upsert(
        "rack",
        np.array([12.0, 1, 0]),
        0.0,
        anchor="node7",
        covariance=np.diag([0.04, 0.01, 0.01]),
        anchor_pose=T_old,
    )
    b = m.upsert("rack", np.array([0.0, 5, 0]), 0.0, anchor="node1")
    m.close()
    m = make_map(tmp_path)  # survives restart
    # Loop closure: node7 actually is at (10, 0.5) and rotated 90 deg about z.
    T_new = np.eye(4)
    T_new[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    T_new[:3, 3] = [10.0, 0.5, 0]
    m.reanchor({"node7": Pose(0.0, T_new), "node1": Pose(0.0, np.eye(4))})
    la, lb = m.get(a), m.get(b)
    assert la is not None and lb is not None and la.covariance is not None
    # Relative to the anchor the landmark was at (2, 1, 0) -> rotated: (-1, 2, 0).
    np.testing.assert_allclose(la.position, [9.0, 2.5, 0.0], atol=1e-9)
    np.testing.assert_allclose(np.diag(la.covariance), [0.01, 0.04, 0.01], atol=1e-9)
    np.testing.assert_allclose(lb.position, [0.0, 5, 0])  # node1 had no previous pose
    # A second reanchor with the same poses is a no-op.
    m.reanchor({"node7": Pose(0.0, T_new)})
    la2 = m.get(a)
    assert la2 is not None
    np.testing.assert_allclose(la2.position, la.position, atol=1e-9)
