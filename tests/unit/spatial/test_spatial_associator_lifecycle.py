from __future__ import annotations

from pathlib import Path

import numpy as np

from fakes import InMemoryLandmarkMap
from recognar.core.config import ClassPolicy, DepthSource, LifecycleConfig, SpatialConfig
from recognar.core.types import (
    CameraIntrinsics,
    Detection,
    EventType,
    LandmarkState,
    Mobility,
    Pose,
)
from recognar.spatial.associator import SpatialAssociator
from recognar.spatial.geometry import ProjectedPoint, look_at
from recognar.spatial.landmark_map import SqliteLandmarkMap
from recognar.spatial.lifecycle import LandmarkLifecycle, LifecycleSettings, transition_event

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
COV = np.eye(3) * 0.05**2
POLICIES = {
    "rack": ClassPolicy(mobility=Mobility.STATIC, radius_m=1.0, min_observations=3),
    "fire": ClassPolicy(
        mobility=Mobility.SEMI_STATIC,
        radius_m=2.0,
        min_observations=2,
        lifecycle=LifecycleConfig(not_seen_after_s=10.0, gone_after_s=60.0),
    ),
    "person": ClassPolicy(mobility=Mobility.DYNAMIC),
}


def det(cls: str) -> Detection:
    return Detection(np.array([0.0, 0, 10, 10]), cls, 0.9)


def pt(x: float, y: float = 0.0, z: float = 0.0) -> ProjectedPoint:
    return ProjectedPoint(np.array([x, y, z]), COV, DepthSource.SENSOR, 5.0)


def sqlite_map(tmp_path: Path) -> SqliteLandmarkMap:
    return SqliteLandmarkMap(SpatialConfig(map_path=tmp_path / "m.db"), {"rack": 1.0, "fire": 2.0})


def test_landmark_created_only_after_min_observations(tmp_path: Path) -> None:
    m = sqlite_map(tmp_path)
    a = SpatialAssociator(m, POLICIES)
    r1 = a.update([det("rack")], [pt(5.0)], 0.0)
    r2 = a.update([det("rack")], [pt(5.05)], 0.1)
    assert r1[0] is not None and r1[0].pending and r2[0] is not None and r2[0].pending
    assert r1[0].candidate_id == r2[0].candidate_id and len(m) == 0
    r3 = a.update([det("rack")], [pt(4.95)], 0.2)
    assert r3[0] is not None and r3[0].gid is not None and r3[0].is_new
    lm = m.get(r3[0].gid)
    assert lm is not None and lm.num_observations == 3
    r4 = a.update([det("rack")], [pt(5.0)], 0.3)
    assert r4[0] is not None and r4[0].gid == r3[0].gid and not r4[0].is_new


def test_single_false_detection_never_becomes_landmark(tmp_path: Path) -> None:
    m = sqlite_map(tmp_path)
    a = SpatialAssociator(m, POLICIES)
    a.update([det("rack")], [pt(3.0)], 0.0)
    for t in range(1, 30):
        a.update([], [], float(t))
    assert len(m) == 0 and a.num_candidates == 0


def test_non_spatial_and_unprojected_detections_are_skipped(tmp_path: Path) -> None:
    a = SpatialAssociator(sqlite_map(tmp_path), POLICIES)
    out = a.update([det("person"), det("rack"), det("unknown")], [pt(1), None, pt(1)], 0.0)
    assert out == [None, None, None]


def test_two_detections_same_class_get_distinct_landmarks(tmp_path: Path) -> None:
    m = sqlite_map(tmp_path)
    a = SpatialAssociator(m, POLICIES)
    for t in range(3):  # two racks 0.8 m apart (inside each other's radius)
        out = a.update([det("rack"), det("rack")], [pt(0.0), pt(0.8)], float(t))
    gids = [o.gid for o in out if o is not None]
    assert len(gids) == 2 and len(set(gids)) == 2 and None not in gids
    # Detections in swapped order are assigned optimally (no double assignment).
    out = a.update([det("rack"), det("rack")], [pt(0.75), pt(0.05)], 5.0)
    assert out[0] is not None and out[1] is not None
    assert out[0].gid == gids[1] and out[1].gid == gids[0]


def test_candidate_near_existing_landmark_is_folded_in(tmp_path: Path) -> None:
    m = sqlite_map(tmp_path)
    gid = m.upsert("rack", np.array([0.0, 0, 0]), 0.0, covariance=COV)
    a = SpatialAssociator(m, POLICIES)
    # 0.6 m off with tight covariances: fails the Mahalanobis gate and is beyond
    # half the radius, so it starts a candidate...
    outs = [a.update([det("rack")], [pt(0.6)], float(t)) for t in range(1, 4)]
    # ...which is merged into the existing landmark instead of creating a duplicate.
    assert outs[-1][0] is not None and outs[-1][0].gid == gid and not outs[-1][0].is_new
    assert len(m) == 1


def test_works_with_generic_landmark_map() -> None:
    m = InMemoryLandmarkMap({"rack": 1.0})
    a = SpatialAssociator(m, POLICIES)
    out = [a.update([det("rack")], [pt(2.0)], float(t)) for t in range(4)]
    assert out[2][0] is not None and out[2][0].is_new
    assert out[3][0] is not None and out[3][0].gid == out[2][0].gid


def test_fire_lifecycle_patrol_scenario(tmp_path: Path) -> None:
    """Patrol 1 sees a fire; patrol 2 sees it again (same gid); patrol 3 it is out:
    NOT_SEEN after 10 s in view, GONE 60 s later; a new fire there reactivates it."""
    m = sqlite_map(tmp_path)
    assoc = SpatialAssociator(m, POLICIES)
    life = LandmarkLifecycle(m, POLICIES, LifecycleSettings(detect_range_m=20.0))
    pose = Pose(0.0, look_at([0, 0, 2], [8, 0, 0]))
    fire_at = 8.0

    def step(t: float, seen: bool) -> tuple[str | None, list[tuple[str, str]]]:
        p = Pose(t, pose.T_world_cam)
        res = assoc.update([det("fire")], [pt(fire_at)], t) if seen else []
        gids = [r.gid for r in res if r is not None and r.gid is not None]
        trs = life.update(p, t, gids, intrinsics=K)
        return (gids[0] if gids else None), [(tr.old.value, tr.new.value) for tr in trs]

    gid = None
    for t in np.arange(0.0, 5.0, 0.5):
        g, trs = step(float(t), True)
        gid = gid or g
        assert trs == []
    assert gid is not None

    # Patrol 2, one hour later: same gid, still ACTIVE, no transitions.
    for t in np.arange(3600.0, 3605.0, 0.5):
        g, trs = step(float(t), True)
        assert g == gid and trs == []

    # Patrol 3: fire extinguished. Being away does not count as unseen time.
    events: list[tuple[float, list[tuple[str, str]]]] = []
    for t in np.arange(7200.0, 7215.0, 0.5):
        _, trs = step(float(t), False)
        if trs:
            events.append((float(t), trs))
    assert events == [(7210.0, [("active", "not_seen")])]
    lm = m.get(gid)
    assert lm is not None and lm.state is LandmarkState.NOT_SEEN

    # Restart: lifecycle resumes the GONE timeout from the persisted state.
    m.close()
    m = sqlite_map(tmp_path)
    life = LandmarkLifecycle(m, POLICIES)
    assert life.update(None, 7260.0, []) == []
    trs2 = life.update(None, 7270.0, [])
    assert [(t.gid, t.new) for t in trs2] == [(gid, LandmarkState.GONE)]
    ev = transition_event(trs2[0])
    assert ev.type is EventType.STATE_CHANGED and ev.observation.state is LandmarkState.GONE
    assert ev.observation.evidence == {"from_not_seen": 1.0}

    # A new fire at the same place reactivates the landmark (same gid).
    assoc = SpatialAssociator(m, POLICIES)
    trs3 = life.update(
        pose,
        9000.0,
        [
            r.gid
            for r in assoc.update(  # type: ignore[misc]
                [det("fire")], [pt(fire_at)], 9000.0
            )
            if r is not None and r.gid
        ],
    )
    assert [(t.gid, t.old, t.new) for t in trs3] == [
        (gid, LandmarkState.GONE, LandmarkState.ACTIVE)
    ]


def test_static_classes_have_no_lifecycle(tmp_path: Path) -> None:
    m = sqlite_map(tmp_path)
    gid = m.upsert("rack", np.array([5.0, 0, 1]), 0.0)
    life = LandmarkLifecycle(m, POLICIES)
    pose = Pose(0.0, look_at([0, 0, 1], [5, 0, 1]))
    for t in range(100):
        assert life.update(pose, float(t), []) == []
    lm = m.get(gid)
    assert lm is not None and lm.state is LandmarkState.ACTIVE
