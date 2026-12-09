"""Build a pose source from a file and the config (used by ``recognar run --pose``)."""

from __future__ import annotations

import math
from pathlib import Path

from recognar.core.config import CameraMountConfig, RecognarConfig
from recognar.core.interfaces import PoseSource
from recognar.core.types import CameraIntrinsics, FloatArray
from recognar.sources.pose_gps import GpsPoseSource
from recognar.sources.pose_list import optical_extrinsic
from recognar.sources.pose_trajectory import TrajectoryPoseSource


def mount_extrinsic(mount: CameraMountConfig | None) -> FloatArray | None:
    """``T_body_cam`` (OpenCV optical camera frame) for a configured mount."""
    if mount is None:
        return None
    return optical_extrinsic(mount.translation, [math.radians(a) for a in mount.rpy_deg])


def camera_intrinsics(config: RecognarConfig) -> CameraIntrinsics | None:
    k = config.camera.intrinsics
    if k is None:
        return None
    return CameraIntrinsics(fx=k.fx, fy=k.fy, cx=k.cx, cy=k.cy, width=k.width, height=k.height)


def open_pose_source(path: str | Path, config: RecognarConfig) -> PoseSource:
    """``.csv`` = GPS/INS fixes (ENU around ``spatial.geo_origin``); anything else = a TUM
    trajectory (``timestamp tx ty tz qx qy qz qw``, e.g. exported from rtabmap)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"pose file not found: {p}")
    T = mount_extrinsic(config.camera.mount)
    if p.suffix.lower() == ".csv":
        return GpsPoseSource(
            p, config.spatial.geo_origin, T_body_cam=T, frame_id=config.spatial.frame_id
        )
    return TrajectoryPoseSource(p, config.spatial.frame_id, T_base_cam=T)
