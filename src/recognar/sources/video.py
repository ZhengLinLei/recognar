"""Frame sources backed by OpenCV: video files and live cameras."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import numpy as np

from recognar.core.types import CameraIntrinsics, Frame


def _import_cv2() -> ModuleType:
    try:
        import cv2  # noqa: PLC0415  (lazy: keep `import recognar` light)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "OpenCV is required for video sources: pip install 'recognar[video]'"
        ) from exc
    return cv2


class _OpenCVSource:
    """Shared reading loop for anything ``cv2.VideoCapture`` can open."""

    def __init__(
        self,
        target: str | int,
        camera_id: str,
        intrinsics: CameraIntrinsics | None,
        stride: int,
        max_frames: int | None,
    ) -> None:
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self._cv2 = _import_cv2()
        self._cap = self._cv2.VideoCapture(target)
        if not self._cap.isOpened():
            raise OSError(f"cannot open video source {target!r}")
        self.camera_id = camera_id
        self.intrinsics = intrinsics
        self.stride = stride
        self.max_frames = max_frames

    @property
    def fps(self) -> float:
        fps = float(self._cap.get(self._cv2.CAP_PROP_FPS))
        return fps if fps > 0 else 0.0

    def _timestamp(self, index: int) -> float:
        raise NotImplementedError

    def frames(self) -> Iterator[Frame]:
        index = -1
        emitted = 0
        while self.max_frames is None or emitted < self.max_frames:
            ok, image = self._cap.read()
            if not ok or image is None:
                break
            index += 1
            if index % self.stride:
                continue
            if image.ndim == 2:  # grayscale camera
                image = self._cv2.cvtColor(image, self._cv2.COLOR_GRAY2BGR)
            yield Frame(
                image=np.ascontiguousarray(image, dtype=np.uint8),
                timestamp=self._timestamp(index),
                camera_id=self.camera_id,
                intrinsics=self.intrinsics,
            )
            emitted += 1

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> _OpenCVSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class VideoFileSource(_OpenCVSource):
    """Reads a video file. Timestamps come from the frame index and the file's FPS,
    offset by ``start_time`` (seconds), so replays are deterministic."""

    def __init__(
        self,
        path: str | Path,
        camera_id: str = "cam0",
        intrinsics: CameraIntrinsics | None = None,
        start_time: float = 0.0,
        stride: int = 1,
        max_frames: int | None = None,
        fallback_fps: float = 30.0,
    ) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        super().__init__(str(path), camera_id, intrinsics, stride, max_frames)
        self.start_time = start_time
        self._fps = self.fps or fallback_fps

    def _timestamp(self, index: int) -> float:
        return self.start_time + index / self._fps


class CameraSource(_OpenCVSource):
    """Reads a live camera. Timestamps come from a monotonic clock (robot clock)."""

    def __init__(
        self,
        device: int | str = 0,
        camera_id: str = "cam0",
        intrinsics: CameraIntrinsics | None = None,
        stride: int = 1,
        max_frames: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(device, camera_id, intrinsics, stride, max_frames)
        self._clock = clock

    def _timestamp(self, index: int) -> float:
        return self._clock()


def open_source(
    spec: str,
    camera_id: str = "cam0",
    intrinsics: CameraIntrinsics | None = None,
    max_frames: int | None = None,
) -> _OpenCVSource:
    """Open a camera if ``spec`` is an integer index or a stream URL, else a video file."""
    if spec.isdigit():
        return CameraSource(int(spec), camera_id, intrinsics, max_frames=max_frames)
    if "://" in spec:
        return CameraSource(spec, camera_id, intrinsics, max_frames=max_frames)
    return VideoFileSource(spec, camera_id, intrinsics, max_frames=max_frames)
