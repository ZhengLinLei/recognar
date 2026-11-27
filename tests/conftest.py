from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from recognar.core.types import CameraIntrinsics, Detection, Frame

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


@pytest.fixture
def frame(intrinsics: CameraIntrinsics) -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=0.0,
        intrinsics=intrinsics,
    )


@pytest.fixture
def person_detection() -> Detection:
    return Detection(
        bbox_xyxy=np.array([100.0, 50.0, 200.0, 400.0]), cls="person", score=0.9, track_id=1
    )


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def write_synthetic_video(path: Path, n_frames: int = 10, fps: float = 10.0) -> Path:
    """Small MJPG video: a white square moving left to right on black."""
    width, height = 64, 48
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened(), "OpenCV cannot write MJPG video"
    for i in range(n_frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        x = 2 + i * 4
        img[10:30, x : x + 16] = 255
        writer.write(img)
    writer.release()
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return write_synthetic_video(tmp_path / "clip.avi")
