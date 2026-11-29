"""Synthetic acceptance scenes for WP-B.

A robot patrols a rectangular loop three times past known static landmarks (traffic
lights, racks, including pairs just over 2R apart). Poses carry per-frame noise and a
per-loop bias (SLAM/odometry error between revisits); detections carry pixel/depth noise,
misses and single-frame false positives. The map is closed and reopened between loops 2
and 3 (restart). Measured:

* revisit consistency: share of loop-2/3 detections of a landmark that get the gid the
  landmark got in loop 1 (target >= 98 %);
* merges: gids assigned to two true landmarks more than 2R apart (target 0);
* ghosts: landmarks created by false positives (target 0).

Run with ``-s`` to print the numbers.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import ClassPolicy, DepthSource, SpatialConfig
from recognar.core.types import CameraIntrinsics, Detection, Frame, Mobility, Pose
from recognar.spatial.engine import SpatialEngine
from recognar.spatial.geometry import look_at, project_to_pixel, robust_depth, to_camera
from recognar.spatial.landmark_map import SqliteLandmarkMap, radii_from_policies

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
POLICIES = {
    "traffic_light": ClassPolicy(mobility=Mobility.STATIC, radius_m=1.5, min_observations=3),
    "rack": ClassPolicy(mobility=Mobility.STATIC, radius_m=1.0, min_observations=3),
}
SIZE = {"traffic_light": (0.4, 1.0), "rack": (1.0, 2.0)}  # width, height (m)


@dataclass(frozen=True)
class TrueLandmark:
    idx: int
    cls: str
    base: np.ndarray  # ground point under the object

    @property
    def center(self) -> np.ndarray:
        return self.base + np.array([0.0, 0.0, SIZE[self.cls][1] / 2])


def make_world(rng: np.random.Generator) -> list[TrueLandmark]:
    lms: list[TrueLandmark] = []
    side = 40.0
    for k in range(10):  # along each edge of the 40 x 40 loop, both sides
        s = 2.0 + k * 3.8
        for edge in range(4):
            off = rng.uniform(3.0, 7.0) * (1 if k % 2 else -1)
            p = [
                np.array([s, off]),
                np.array([side + off, s]),
                np.array([side - s, side + off]),
                np.array([off, side - s]),
            ][edge]
            cls = "traffic_light" if (k + edge) % 3 == 0 else "rack"
            if any(np.linalg.norm(o.base[:2] - p) < 3.5 for o in lms):
                continue  # keep random landmarks well separated (pairs are added below)
            lms.append(TrueLandmark(len(lms), cls, np.array([p[0], p[1], 0.0])))
    # Close pairs just over 2R apart (must never be merged).
    lms.append(TrueLandmark(len(lms), "rack", np.array([20.0, -9.0, 0.0])))
    lms.append(TrueLandmark(len(lms), "rack", np.array([22.1, -9.0, 0.0])))
    lms.append(TrueLandmark(len(lms), "traffic_light", np.array([41.0, 30.0, 0.0])))
    lms.append(TrueLandmark(len(lms), "traffic_light", np.array([47.2, 30.0, 0.0])))
    return lms


def loop_poses(step: float = 0.5) -> list[tuple[np.ndarray, np.ndarray]]:
    corners = [np.array(c, dtype=float) for c in [(0, 0), (40, 0), (40, 40), (0, 40), (0, 0)]]
    out = []
    for a, b in itertools.pairwise(corners):
        n = int(np.linalg.norm(b - a) / step)
        d = (b - a) / np.linalg.norm(b - a)
        for i in range(n):
            out.append((a + d * i * step, d))
    return out


def noisy_pose(
    t: float,
    pos: np.ndarray,
    heading: np.ndarray,
    bias: np.ndarray,
    rng: np.random.Generator,
    cam_z: float,
    tilt: float,
) -> tuple[Pose, Pose]:
    """True camera pose and the noisy estimate the robot believes."""
    true_T = look_at(
        [pos[0], pos[1], cam_z], [pos[0] + heading[0], pos[1] + heading[1], cam_z - tilt]
    )
    yaw = rng.normal(0, math.radians(0.3)) + bias[2]
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    est_T = true_T.copy()
    est_T[:3, :3] = R @ true_T[:3, :3]
    est_T[:2, 3] += bias[:2] + rng.normal(0, 0.03, 2)
    return Pose(t, true_T), Pose(t, est_T)


def observe(lm: TrueLandmark, pose: Pose) -> tuple[np.ndarray, float] | None:
    w, h = SIZE[lm.cls]
    c = to_camera(pose, lm.center)
    if c[2] < 1.0 or np.linalg.norm(c) > 25.0:
        return None
    top = project_to_pixel(to_camera(pose, lm.base + np.array([0.0, 0.0, h])), K)
    bot = project_to_pixel(to_camera(pose, lm.base), K)
    ctr = project_to_pixel(c, K)
    if top is None or bot is None or ctr is None:
        return None
    half_w = K.fx * w / 2 / c[2]
    box = np.array([ctr[0] - half_w, top[1], ctr[0] + half_w, bot[1]])
    if box[0] < 0 or box[2] > K.width or box[1] < 0 or box[3] > K.height:
        return None
    if box[2] - box[0] < 8:
        return None
    return box, float(c[2])


def run_patrols(  # noqa: PLR0912, PLR0915
    tmp_path: Path, use_depth: bool, seed: int
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    world = make_world(rng)
    cfg = SpatialConfig(
        map_path=tmp_path / f"sim{int(use_depth)}.db",
        depth_sources=(DepthSource.SENSOR,) if use_depth else (DepthSource.GROUND_PLANE,),
        max_range_m=30.0,
    )
    radii = radii_from_policies(POLICIES)
    lm_map = SqliteLandmarkMap(cfg, radii, intrinsics=K)
    engine = SpatialEngine(lm_map, POLICIES, cfg)
    path = loop_poses()
    # RGB-D ground robot (camera 1.2 m, tilted ~8 deg down) or ground-plane drone
    # (camera 6 m high, tilted ~31 deg down: the ground-plane method needs a steep view).
    platform = (1.2, 0.15) if use_depth else (6.0, 0.6)
    gids_by_loop: dict[int, dict[int, list[str | None]]] = defaultdict(lambda: defaultdict(list))
    false_gids: set[str] = set()
    n_fp = 0
    t = 0.0
    next_track = 10_000
    for loop in range(3):
        if loop == 2:  # restart between patrols
            lm_map.close()
            lm_map = SqliteLandmarkMap(cfg, radii, intrinsics=K)
            engine = SpatialEngine(lm_map, POLICIES, cfg)
        bias = np.array([rng.normal(0, 0.2), rng.normal(0, 0.2), rng.normal(0, 0.005)])
        engine.reset()
        for pos, heading in path:
            t += 0.2
            true_pose, est_pose = noisy_pose(t, pos, heading, bias, rng, *platform)
            dets: list[Detection] = []
            truth: list[int | None] = []
            depth = np.zeros((K.height, K.width)) if use_depth else None
            visible = []
            for lm in world:
                obs = observe(lm, true_pose)
                if obs is None or rng.random() < 0.1:  # 10 % misses
                    continue
                box = obs[0] + rng.normal(0, 1.5, 4)
                box[2], box[3] = max(box[2], box[0] + 1), max(box[3], box[1] + 1)
                visible.append((obs[1], lm, box))
            visible.sort(key=lambda v: -v[0])  # far first: nearer objects occlude
            if depth is not None:
                for z, _, box in visible:
                    x1, y1, x2, y2 = (int(v) for v in np.clip(box, 0, [639, 479, 639, 479]))
                    depth[y1 : y2 + 1, x1 : x2 + 1] = z + rng.normal(0, 0.01 + 0.001 * z * z)
            for z, lm, box in visible:
                if depth is not None:  # mostly occluded objects are not detected
                    est = robust_depth(Detection(box, lm.cls, 0.9), depth)
                    if est is None or abs(est[0] - z) > 0.3:
                        continue
                dets.append(Detection(box, lm.cls, 0.9, track_id=lm.idx + 1000 * loop))
                truth.append(lm.idx)
            if rng.random() < 0.05:  # single-frame false positive
                n_fp += 1
                u, v = rng.uniform(50, 590), rng.uniform(260, 430)
                box = np.array([u - 15, v - 40, u + 15, v])
                if depth is not None:
                    depth[int(v) - 40 : int(v), int(u) - 15 : int(u) + 15] = rng.uniform(3, 20)
                cls = str(rng.choice(["rack", "traffic_light"]))
                dets.append(Detection(box, cls, 0.5, track_id=next_track))
                next_track += 1
                truth.append(None)
            img = np.zeros((K.height, K.width, 3), np.uint8)
            frame = Frame(img, t, intrinsics=K, depth=depth)
            res = engine.process(frame, est_pose, dets)
            for a, idx in zip(res.assignments, truth, strict=True):
                gid = None if a is None else a.gid
                if a is None:
                    continue  # not projected (e.g. ray too flat): not an association
                if idx is None:
                    if gid is not None:
                        false_gids.add(gid)
                else:
                    gids_by_loop[loop][idx].append(gid)

    # Metrics
    ref: dict[int, str] = {}
    for idx, gids in gids_by_loop[0].items():
        resolved = [g for g in gids if g is not None]
        if resolved:
            ref[idx] = Counter(resolved).most_common(1)[0][0]
    revisits = same = 0
    for loop in (1, 2):
        for idx, gids in gids_by_loop[loop].items():
            for g in gids:
                if idx not in ref:
                    continue
                revisits += 1
                same += g == ref[idx]
    owners: dict[str, set[int]] = defaultdict(set)
    for loop_map in gids_by_loop.values():
        for idx, gids in loop_map.items():
            for g in gids:
                if g is not None:
                    owners[g].add(idx)
    merges = 0
    for idxs in owners.values():
        for a in idxs:
            for b in idxs:
                if a < b:
                    la, lb = world[a], world[b]
                    r = POLICIES[la.cls].radius_m
                    if np.linalg.norm(la.base - lb.base) > 2 * r:
                        merges += 1
    true_gids = set(owners)
    ghosts = len([lm for lm in lm_map.landmarks() if lm.gid not in true_gids])
    lm_map.close()
    return {
        "landmarks_seen": float(len(ref)),
        "landmarks_true": float(len(world)),
        "revisit_consistency": same / max(1, revisits),
        "revisits": float(revisits),
        "merges": float(merges),
        "ghosts": float(ghosts),
        "false_positive_gids": float(len(false_gids - true_gids)),
        "false_positives": float(n_fp),
    }


@pytest.mark.parametrize("use_depth", [True, False], ids=["rgbd", "ground_plane"])
def test_static_landmarks_keep_gid_across_patrols(tmp_path: Path, use_depth: bool) -> None:
    rates = [run_patrols(tmp_path / str(seed), use_depth, seed) for seed in range(3)]
    for r in rates:
        print(
            f"\n[{'rgbd' if use_depth else 'ground_plane'}] "
            + " ".join(f"{k}={v:.4g}" for k, v in r.items())
        )
        assert r["landmarks_seen"] >= 0.9 * r["landmarks_true"]
        assert r["revisit_consistency"] >= 0.98
        assert r["merges"] == 0
        assert r["ghosts"] == 0
