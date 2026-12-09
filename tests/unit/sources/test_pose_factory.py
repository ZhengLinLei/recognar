from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import RecognarConfig
from recognar.core.types import Pose
from recognar.sources.pose import camera_intrinsics, mount_extrinsic, open_pose_source
from recognar.sources.pose_gps import GpsPoseSource
from recognar.sources.pose_trajectory import TrajectoryPoseSource, write_tum


def config(**camera: object) -> RecognarConfig:
    return RecognarConfig.model_validate(
        {
            "camera": camera,
            "spatial": {
                "frame_id": "odom",
                "geo_origin": {"latitude": 40.0, "longitude": -3.0, "altitude": 600.0},
            },
        }
    )


def test_camera_intrinsics_and_mount() -> None:
    assert camera_intrinsics(config()) is None and mount_extrinsic(None) is None
    k = camera_intrinsics(
        config(intrinsics={"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480})
    )
    assert k is not None and (k.fx, k.width) == (500, 640)
    nadir = config(mount={"translation": [0, 0, -0.1], "rpy_deg": [0, 90, 0]}).camera.mount
    T = mount_extrinsic(nadir)
    assert T is not None
    assert np.allclose(T[:3, 2], [0, 0, -1], atol=1e-9)  # optical axis points down
    assert np.allclose(T[:3, 3], [0, 0, -0.1])


def test_tum_file_with_mount(tmp_path: Path) -> None:
    path = tmp_path / "traj.txt"
    write_tum(path, [Pose(float(t), np.eye(4)) for t in range(3)])
    src = open_pose_source(path, config(mount={"rpy_deg": [0, 0, 0]}))
    assert isinstance(src, TrajectoryPoseSource) and src.frame_id == "odom"
    pose = src.pose_at(1.0)
    assert pose is not None
    assert np.allclose(pose.T_world_cam[:3, 2], [1, 0, 0])  # camera looks along body x


def test_gps_csv(tmp_path: Path) -> None:
    path = tmp_path / "gps.csv"
    path.write_text("timestamp,lat,lon,alt,yaw\n0,40.0,-3.0,660,0\n1,40.0,-3.0,660,0\n")
    src = open_pose_source(path, config(mount={"rpy_deg": [0, 90, 0]}))
    assert isinstance(src, GpsPoseSource)
    pose = src.pose_at(0.5)
    assert pose is not None
    assert math.isclose(pose.T_world_cam[2, 3], 60.0, abs_tol=1e-3)  # 60 m above the origin
    assert np.allclose(pose.T_world_cam[:3, 2], [0, 0, -1], atol=1e-9)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        open_pose_source(tmp_path / "nope.txt", config())
