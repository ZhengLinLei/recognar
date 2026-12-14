"""Street landmarks: a ground robot with SLAM / odometry (e.g. rtabmap) gives every
physical traffic light, stop sign and hydrant the same gid on every lap.

Real run (video + TUM trajectory exported from rtabmap, RGB-D depth optional):

    python -m examples.street_landmarks --source lap.mp4 --pose lap_poses.txt

Demo (synthetic, no model or data needed): three laps of a 40 m x 40 m block with
odometry drift between laps and a process restart before the third lap.

    python -m examples.street_landmarks --demo
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np

from examples.sim import FrameList, SceneSettings, ScriptedDetector, WorldObject, frames
from examples.viewer import Viewer, add_window_args, attach, open_frames, viewers_enabled
from recognar.api import Recognar
from recognar.core.config import RecognarConfig, load_config
from recognar.core.types import CameraIntrinsics, EventType, IdentityEvent, Pose
from recognar.sources.pose import camera_intrinsics, open_pose_source
from recognar.sources.pose_list import make_transform, rpy_to_matrix
from recognar.sources.pose_trajectory import write_tum

CONFIG = Path(__file__).resolve().parents[1] / "configs/scenarios/street_landmarks.yaml"


def run(
    config: RecognarConfig, source: str, pose_path: str, viewer: Viewer | None = None
) -> dict[str, dict[str, object]]:
    """One lap on a real video + trajectory; returns landmarks by gid."""
    landmarks: dict[str, dict[str, object]] = {}

    def on_event(event: IdentityEvent) -> None:
        obs = event.observation
        entry = landmarks.setdefault(obs.gid, {"cls": obs.cls, "sightings": 0})
        entry["sightings"] = int(entry["sightings"]) + 1  # type: ignore[call-overload]
        if obs.world_position is not None:
            entry["position"] = np.round(obs.world_position, 2).tolist()

    pose = open_pose_source(pose_path, config)
    if viewer is not None:
        viewer.pose_source = pose
    with Recognar(config, pose_source=pose, use_config_outputs=False) as app:
        app.on([EventType.NEW_IDENTITY, EventType.REAPPEARED], on_event)
        frames_in, on_events = attach(viewer, app, open_frames(config, source))
        app.run(frames_in, on_events=on_events)
    return landmarks


# --- synthetic demo -------------------------------------------------------------------

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
SIDE = 40.0
SPEED = 2.0
FPS = 5.0


def world() -> list[WorldObject]:
    objs: list[WorldObject] = []
    for i, (x, y) in enumerate(
        [(12.0, -4.0), (28.0, 4.5), (44.5, 14.0), (36.0, 44.0), (-4.5, 30.0)]
    ):
        objs.append(WorldObject(f"light{i}", "traffic light", (x, y, 3.0), (0.4, 1.0)))
    objs.append(
        WorldObject("light5", "traffic light", (14.5, -4.0, 3.0), (0.4, 1.0))
    )  # 2.5 m from light0
    for i, (x, y) in enumerate([(20.0, -3.5), (43.5, 30.0), (10.0, 43.5)]):
        objs.append(WorldObject(f"stop{i}", "stop sign", (x, y, 1.8), (0.75, 0.75)))
    for i, (x, y) in enumerate([(30.0, -2.5), (42.5, 22.0)]):
        objs.append(WorldObject(f"hydrant{i}", "fire hydrant", (x, y, 0.4), (0.3, 0.8)))
    return objs


def lap(t0: float, drift: tuple[float, float, float]) -> list[Pose]:
    """Body poses (x fwd, y left, z up) around the block, counter-clockwise, with a
    constant odometry error ``drift`` = (dx, dy, dyaw_deg) for the whole lap."""
    corners = [(0.0, 0.0), (SIDE, 0.0), (SIDE, SIDE), (0.0, SIDE), (0.0, 0.0)]
    dx, dy, dyaw = drift
    poses = []
    t = t0
    for (x0, y0), (x1, y1) in pairwise(corners):
        yaw = math.atan2(y1 - y0, x1 - x0)
        n = int(SIDE / SPEED * FPS)
        for k in range(n):
            s = k / n
            p = np.array([x0 + s * (x1 - x0) + dx, y0 + s * (y1 - y0) + dy, 0.0])
            R = rpy_to_matrix(0.0, 0.0, yaw + math.radians(dyaw))
            poses.append(Pose(t, make_transform(R, p)))
            t += 1.0 / FPS
    return poses


def demo_config(workdir: Path) -> RecognarConfig:
    data = load_config(CONFIG).model_dump(mode="json")
    data["camera"] = {
        "intrinsics": {
            "fx": K.fx,
            "fy": K.fy,
            "cx": K.cx,
            "cy": K.cy,
            "width": K.width,
            "height": K.height,
        },
        "mount": {"translation": (0.2, 0.0, 1.2), "rpy_deg": (0.0, -5.0, 0.0)},  # tilted up 5 deg
    }
    data["spatial"]["map_path"] = str(workdir / "street.db")
    data["outputs"] = []
    return RecognarConfig.model_validate(data)


def demo(
    workdir: Path, verbose: bool = True, viewer: Viewer | None = None
) -> dict[str, list[set[str]]]:
    """Three laps; returns, per true landmark, the set of gids it got on each lap."""
    cfg = demo_config(workdir)
    objects = world()
    drifts = [(0.0, 0.0, 0.0), (0.3, -0.2, 0.5), (-0.25, 0.3, -0.4)]
    per_lap: dict[str, list[set[str]]] = defaultdict(lambda: [set(), set(), set()])
    app: Recognar | None = None
    for i, drift in enumerate(drifts):
        t0 = 1000.0 + 600.0 * i
        tum = workdir / f"lap{i + 1}.txt"
        poses = lap(t0, drift)
        write_tum(tum, poses)
        pose_source = open_pose_source(tum, cfg)
        k = camera_intrinsics(cfg)
        assert k is not None
        det = ScriptedDetector(
            objects, pose_source, k, SceneSettings(max_range_m=30.0, with_depth=True, seed=i)
        )
        if app is None or i == 2:  # lap 3 starts after a process restart
            if app is not None:
                app.close()
            app = Recognar(cfg, detector=det, pose_source=pose_source, use_config_outputs=False)
        else:  # same process, new trajectory file and tracker
            app.pipeline.detector = det
            app.pipeline.pose_source = pose_source
            app.reset()

        def collect(events: list[IdentityEvent], lap_idx: int = i) -> None:
            for e in events:
                pos = e.observation.world_position
                if pos is None or e.type is EventType.LOST:
                    continue
                true = min(objects, key=lambda o: float(np.linalg.norm(np.array(o.position) - pos)))
                per_lap[true.name][lap_idx].add(e.observation.gid)

        if viewer is not None:
            viewer.synthetic = True
            viewer.new_run(f"lap {i + 1}" + (" (after a restart)" if i == 2 else ""), pose_source)
        source, on_events = attach(
            viewer, app, FrameList(frames(det, [p.timestamp for p in poses])), collect
        )
        app.run(source, on_events=on_events)
        if viewer is not None and viewer.quit:
            break
        if verbose:
            print(f"lap {i + 1}: {sum(len(v[i]) for v in per_lap.values())} landmark sightings")
    if app is not None:
        app.close()
    return dict(per_lap)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--demo", action="store_true", help="run the synthetic three-lap demo")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--source", help="video file / stream")
    p.add_argument("--pose", help="TUM trajectory (timestamp tx ty tz qx qy qz qw)")
    add_window_args(p)
    args = p.parse_args(argv)
    viewer = Viewer("street landmarks", paused=args.paused) if viewers_enabled(args) else None
    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            per_lap = demo(Path(tmp), viewer=viewer)
        if viewer is not None:
            viewer.close()
        for name, laps in sorted(per_lap.items()):
            print(f"  {name:10s} " + "  ".join(",".join(sorted(g)) or "-" for g in laps))
        return 0
    if not (args.source and args.pose):
        p.error("--source and --pose are required (or --demo)")
    for gid, info in run(load_config(args.config), args.source, args.pose, viewer).items():
        print(gid, info)
    if viewer is not None:
        viewer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
