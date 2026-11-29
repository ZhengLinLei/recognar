"""MOTChallenge (MOT17 / MOT20) sequence loader.

Layout of one sequence (as extracted from ``MOT17.zip`` / ``MOT20.zip``)::

    MOT17-02-FRCNN/
        seqinfo.ini      # frameRate, seqLength, imWidth, imHeight, imExt
        img1/000001.jpg ...
        gt/gt.txt        # train split only
"""

from __future__ import annotations

import configparser
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from eval.metrics.tracking import MotData, load_mot
from recognar.core.types import Frame


class MotSequence:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        ini = self.root / "seqinfo.ini"
        if not ini.is_file():
            raise FileNotFoundError(f"{ini} not found (is this a MOTChallenge sequence?)")
        parser = configparser.ConfigParser()
        parser.read(ini)
        sec = parser["Sequence"]
        self.name = sec.get("name", self.root.name)
        self.fps = float(sec.get("frameRate", "30"))
        self.length = int(sec.get("seqLength", "0"))
        self.im_dir = self.root / sec.get("imDir", "img1")
        self.im_ext = sec.get("imExt", ".jpg")

    def load_gt(self, min_visibility: float | None = None) -> MotData:
        """Pedestrians (class 1) with the 'consider' flag set."""
        return load_mot(
            self.root / "gt" / "gt.txt", min_conf=1, classes=(1,), min_visibility=min_visibility
        )

    def frame_source(self, start_time: float = 0.0, camera_id: str = "cam0") -> ImageFolderSource:
        return ImageFolderSource(self.im_dir, self.fps, self.im_ext, start_time, camera_id)


class ImageFolderSource:
    """``FrameSource`` over numbered images; frame ``i`` (0-based, sorted by name) is at
    ``start_time + i / fps``."""

    def __init__(
        self,
        folder: str | Path,
        fps: float,
        ext: str = ".jpg",
        start_time: float = 0.0,
        camera_id: str = "cam0",
    ) -> None:
        self.paths = sorted(Path(folder).glob(f"*{ext}"))
        self.fps = fps
        self.start_time = start_time
        self.camera_id = camera_id

    def frames(self) -> Iterator[Frame]:
        import cv2  # noqa: PLC0415  (optional: recognar[video])

        for i, path in enumerate(self.paths):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"cannot read {path}")
            yield Frame(
                image=np.ascontiguousarray(img, dtype=np.uint8),
                timestamp=self.start_time + i / self.fps,
                camera_id=self.camera_id,
            )

    def close(self) -> None:
        pass
