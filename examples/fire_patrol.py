"""Fire-patrol drone: the same fire seen on a later patrol keeps its gid; new fires get a
new one; fires that are no longer burning become NOT_SEEN, then GONE.

Real run (custom fire/smoke detector, GPS/INS log with lat, lon, alt, heading):

    python -m examples.fire_patrol --source patrol.mp4 --pose patrol_gps.csv

Demo (synthetic, no model or data needed): two patrols one day apart over the same area,
with a process restart in between. Day 1: fires A and B. Day 2: A still burns, B is out,
C is new.

    python -m examples.fire_patrol --demo
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from examples.sim import FrameList, SceneSettings, ScriptedDetector, WorldObject, frames
from examples.viewer import Viewer, add_window_args, attach, open_frames, viewers_enabled
from recognar.api import Recognar
from recognar.core.config import RecognarConfig, load_config
from recognar.core.types import CameraIntrinsics, EventType, IdentityEvent
from recognar.sources.pose import camera_intrinsics, open_pose_source
from recognar.sources.pose_gps import EnuConverter

CONFIG = Path(__file__).resolve().parents[1] / "configs/scenarios/fire_patrol_drone.yaml"
DAY = 86400.0


@dataclass
class FireReport:
    """What the operator gets: fires by gid with their last state and position."""

    converter: EnuConverter | None = None
    fires: dict[str, dict[str, object]] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def __call__(self, event: IdentityEvent) -> None:
        obs = event.observation
        if obs.cls != "fire":
            return
        entry = self.fires.setdefault(obs.gid, {"state": "active", "first_seen": obs.first_seen})
        if obs.world_position is not None:
            entry["enu"] = np.round(obs.world_position, 1).tolist()
            if self.converter is not None:
                lat, lon, _ = self.converter.to_geodetic(obs.world_position)
                entry["latlon"] = (round(lat, 6), round(lon, 6))
        if event.type is EventType.STATE_CHANGED and obs.state is not None:
            entry["state"] = obs.state.value
        elif event.type in (EventType.NEW_IDENTITY, EventType.REAPPEARED):
            entry["state"] = "active"
        self.log.append(f"t={event.timestamp:.0f} {event.type.value} {obs.gid} {entry['state']}")


def run(
    config: RecognarConfig,
    source: str,
    pose_path: str,
    report: FireReport | None = None,
    viewer: Viewer | None = None,
) -> FireReport:
    """Run one patrol on a real video + GPS log."""
    report = report or FireReport()
    pose = open_pose_source(pose_path, config)
    report.converter = getattr(pose, "converter", None)
    if viewer is not None:
        viewer.pose_source = pose
    with Recognar(config, pose_source=pose, use_config_outputs=False) as app:
        app.on([EventType.NEW_IDENTITY, EventType.REAPPEARED, EventType.STATE_CHANGED], report)
        frames_in, on_events = attach(viewer, app, open_frames(config, source))
        app.run(frames_in, on_events=on_events)
    return report


# --- synthetic demo -------------------------------------------------------------------

K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
ALTITUDE = 60.0
SPEED = 10.0
FPS = 2.0


def demo_config(workdir: Path) -> RecognarConfig:
    cfg = load_config(CONFIG)
    k = {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "width": K.width, "height": K.height}
    camera = {"intrinsics": k, "mount": {"rpy_deg": (0.0, 90.0, 0.0)}}  # nadir camera
    data = cfg.model_dump(mode="json")
    data["camera"] = camera
    data["spatial"]["map_path"] = str(workdir / "fires.db")
    data["outputs"] = []
    return RecognarConfig.model_validate(data)


def lawnmower(t0: float) -> list[tuple[float, np.ndarray, float]]:
    """(t, ENU position, ENU yaw) along three 300 m strips 50 m apart."""
    out = []
    t = t0
    for strip in range(3):
        y = 50.0 * strip
        xs = np.arange(0.0, 300.0 + 1e-6, SPEED / FPS)
        yaw = 0.0 if strip % 2 == 0 else math.pi
        for x in xs if strip % 2 == 0 else xs[::-1]:
            out.append((t, np.array([x, y, ALTITUDE]), yaw))
            t += 1.0 / FPS
        t += 5.0  # turn
    return out


def write_gps_csv(
    path: Path, track: Sequence[tuple[float, np.ndarray, float]], conv: EnuConverter
) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "lat", "lon", "alt", "yaw"])
        for t, enu, yaw in track:
            lat, lon, alt = conv.to_geodetic(enu)
            w.writerow(
                [f"{t:.3f}", f"{lat:.9f}", f"{lon:.9f}", f"{alt:.3f}", f"{math.degrees(yaw):.3f}"]
            )


def demo(workdir: Path, verbose: bool = True, viewer: Viewer | None = None) -> dict[str, list[str]]:
    """Two patrols; returns, per true fire, the gids it got on each day (and the report)."""
    cfg = demo_config(workdir)
    assert cfg.spatial.geo_origin is not None
    conv = EnuConverter(cfg.spatial.geo_origin)
    day1 = 1_000.0
    day2 = day1 + DAY
    fires = [
        WorldObject("A", "fire", (100.0, 5.0, 0.0), (4.0, 3.0), base_on_ground=True),
        WorldObject("B", "fire", (210.0, 45.0, 0.0), (4.0, 3.0), lambda t: t < day2, True),
        WorldObject("C", "fire", (160.0, 95.0, 0.0), (4.0, 3.0), lambda t: t >= day2, True),
    ]
    gids: dict[str, list[str]] = {f.name: [] for f in fires}
    report = FireReport(conv)
    for day, t0 in (("day 1", day1), ("day 2", day2)):
        track = lawnmower(t0)
        csv_path = workdir / f"gps_{day.replace(' ', '')}.csv"
        write_gps_csv(csv_path, track, conv)
        pose = open_pose_source(csv_path, cfg)
        k = camera_intrinsics(cfg)
        assert k is not None
        det = ScriptedDetector(fires, pose, k, SceneSettings(max_range_m=200.0, seed=int(t0)))
        # A new process each day: everything but the landmark map is forgotten.
        with Recognar(cfg, detector=det, pose_source=pose, use_config_outputs=False) as app:
            app.on([EventType.NEW_IDENTITY, EventType.REAPPEARED, EventType.STATE_CHANGED], report)

            def collect(events: list[IdentityEvent]) -> None:
                for e in events:
                    pos = e.observation.world_position
                    if pos is None:
                        continue
                    xy = pos[:2]
                    true = min(fires, key=lambda f: np.linalg.norm(np.array(f.position[:2]) - xy))
                    if e.observation.gid not in gids[true.name]:
                        gids[true.name].append(e.observation.gid)

            if viewer is not None:
                viewer.synthetic = True
                viewer.new_run(f"{day}: drone takes off", pose)
            source, on_events = attach(
                viewer, app, FrameList(frames(det, [t for t, _, _ in track])), collect
            )
            app.run(source, on_events=on_events)
        if viewer is not None and viewer.quit:
            break
        if verbose:
            print(f"--- after {day}")
            for gid, info in report.fires.items():
                state, enu, latlon = info.get("state"), info.get("enu"), info.get("latlon")
                print(f"  {gid}  {state}  ENU {enu}  lat/lon {latlon}")
    return gids


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--demo", action="store_true", help="run the synthetic two-day demo")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--source", help="video file / stream")
    p.add_argument("--pose", help="GPS CSV (timestamp, lat, lon, alt, heading|yaw)")
    add_window_args(p)
    args = p.parse_args(argv)
    viewer = Viewer("fire patrol", paused=args.paused) if viewers_enabled(args) else None
    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            gids = demo(Path(tmp), viewer=viewer)
        if viewer is not None:
            viewer.close()
        print("--- gids per true fire (day 1, then day 2):")
        for name, g in gids.items():
            print(f"  fire {name}: {g}")
        return 0
    if not (args.source and args.pose):
        p.error("--source and --pose are required (or --demo)")
    report = run(load_config(args.config), args.source, args.pose, viewer=viewer)
    if viewer is not None:
        viewer.close()
    for gid, info in report.fires.items():
        print(gid, info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
