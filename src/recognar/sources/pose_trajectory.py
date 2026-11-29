"""Pose source from a TUM-format trajectory file.

Each non-empty, non-``#`` line is ``timestamp tx ty tz qx qy qz qw`` (whitespace or comma
separated). rtabmap (``rtabmap-export --poses_format 11`` / "TUM" in the GUI), ORB-SLAM,
evo and most SLAM tools can write it.

The poses in the file may be camera poses (``T_base_cam`` = None) or robot base poses;
in the latter case pass the camera extrinsic ``T_base_cam`` (see
``pose_list.optical_extrinsic`` for a camera mounted on a ROS x-forward/z-up base).
Note that SLAM tools differ: rtabmap exports ``base_link`` poses (ROS axes), visual SLAM
systems usually export optical camera poses (OpenCV axes).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from recognar.core.types import FloatArray, Pose
from recognar.sources.pose_list import (
    ListPoseSource,
    make_transform,
    matrix_to_quat,
    quat_to_matrix,
)


def parse_tum_line(line: str, frame_id: str = "map") -> Pose | None:
    """Parse one TUM line; None for comments and blank lines."""
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    parts = text.replace(",", " ").split()
    if len(parts) != 8:
        raise ValueError(f"expected 8 TUM fields, got {len(parts)}: {text!r}")
    t, x, y, z, qx, qy, qz, qw = (float(v) for v in parts)
    T = make_transform(quat_to_matrix((qx, qy, qz, qw)), (x, y, z))
    return Pose(timestamp=t, T_world_cam=T, frame_id=frame_id)


def read_tum(lines: Iterable[str], frame_id: str = "map") -> list[Pose]:
    out: list[Pose] = []
    for n, line in enumerate(lines, 1):
        try:
            pose = parse_tum_line(line, frame_id)
        except ValueError as exc:
            raise ValueError(f"line {n}: {exc}") from exc
        if pose is not None:
            out.append(pose)
    return out


class TrajectoryPoseSource(ListPoseSource):
    """``PoseSource`` over a TUM trajectory file, with SLERP interpolation."""

    def __init__(
        self,
        path: str | Path,
        frame_id: str = "map",
        *,
        T_base_cam: FloatArray | None = None,
        max_gap_s: float = 1.0,
        tolerance_s: float = 0.0,
    ) -> None:
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as fh:
            poses = read_tum(fh, frame_id)
        super().__init__(
            poses,
            frame_id,
            T_base_cam=T_base_cam,
            max_gap_s=max_gap_s,
            tolerance_s=tolerance_s,
        )


def write_tum(path: str | Path, poses: Iterable[Pose]) -> None:
    """Write poses as a TUM trajectory (useful for tests and exporting)."""
    with Path(path).open("w", encoding="utf-8") as fh:
        fh.write("# timestamp tx ty tz qx qy qz qw\n")
        for p in poses:
            q = matrix_to_quat(p.rotation)
            vals = [p.timestamp, *np.asarray(p.translation).tolist(), *q.tolist()]
            fh.write(" ".join(f"{v:.9f}" for v in vals) + "\n")
