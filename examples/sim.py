"""Synthetic scenes for the scenario demos: a moving camera with a known pose looks at
objects at known world positions; a scripted detector reports their boxes.

The pose comes from the *same* pose source the pipeline uses (a TUM trajectory or a GPS
CSV written by the demo), so the demos exercise the real file formats end to end. Boxes
get pixel noise, a few misses and false positives; an optional depth image holds each
object's true depth inside its box (an RGB-D / stereo camera).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from recognar.core.interfaces import PoseSource
from recognar.core.types import CameraIntrinsics, Detection, Frame, Pose
from recognar.spatial.geometry import project_to_pixel, to_camera


def _always(_t: float) -> bool:
    return True


@dataclass(frozen=True)
class WorldObject:
    """An object of class ``cls`` whose box spans ``size`` (width, height in m) around
    ``position``; ``base_on_ground`` = ``position`` is its foot (fires), else its centre."""

    name: str
    cls: str
    position: tuple[float, float, float]
    size: tuple[float, float]
    present: Callable[[float], bool] = _always
    base_on_ground: bool = False

    def corners(self) -> list[np.ndarray]:
        x, y, z = self.position
        w, h = self.size
        z0, z1 = (z, z + h) if self.base_on_ground else (z - h / 2, z + h / 2)
        return [
            np.array([x + dx, y + dy, zz])
            for dx in (-w / 2, w / 2)
            for dy in (-w / 2, w / 2)
            for zz in (z0, z1)
        ]


@dataclass
class SceneSettings:
    max_range_m: float = 40.0
    pixel_noise: float = 1.5
    miss_rate: float = 0.05
    false_positive_rate: float = 0.02
    """Per frame: probability of one spurious box of a random class."""
    min_box_px: float = 6.0
    with_depth: bool = False
    seed: int = 0


@dataclass
class ScriptedDetector:
    """A ``Detector`` that renders ``objects`` with the camera pose at each frame's time.
    Track ids are stable per object within a session (``reset`` starts new ones, like a
    real tracker after a restart)."""

    objects: Sequence[WorldObject]
    poses: PoseSource
    intrinsics: CameraIntrinsics
    settings: SceneSettings = field(default_factory=SceneSettings)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.settings.seed)
        self._track_base = 0
        self._cache: dict[float, list[Detection]] = {}

    @property
    def class_names(self) -> Sequence[str]:
        return sorted({o.cls for o in self.objects})

    def reset(self) -> None:
        self._track_base += 1000

    def detect(self, frame: Frame) -> list[Detection]:
        cached = self._cache.pop(frame.timestamp, None)
        if cached is not None:
            return cached
        pose = self.poses.pose_at(frame.timestamp)
        return [] if pose is None else self.render(pose, frame.timestamp)[0]

    def render(self, pose: Pose, t: float) -> tuple[list[Detection], np.ndarray | None]:
        s, k, rng = self.settings, self.intrinsics, self._rng
        dets: list[Detection] = []
        depth = np.full((k.height, k.width), np.nan) if s.with_depth else None
        visible = []
        for i, obj in enumerate(self.objects):
            if not obj.present(t):
                continue
            box_z = _box(obj, pose, k, s.max_range_m)
            if box_z is None or rng.random() < s.miss_rate:
                continue
            box, z = box_z
            visible.append((z, i, box))
        for z, i, box in sorted(visible, reverse=True):  # far first: near ones overwrite
            noisy = box + rng.normal(0, s.pixel_noise, 4)
            noisy = np.clip(noisy, 0, [k.width - 1, k.height - 1, k.width - 1, k.height - 1])
            if min(noisy[2] - noisy[0], noisy[3] - noisy[1]) < s.min_box_px:
                continue
            obj = self.objects[i]
            dets.append(Detection(noisy, obj.cls, 0.85, track_id=self._track_base + i + 1))
            if depth is not None:
                x1, y1, x2, y2 = (int(v) for v in box)
                depth[max(y1, 0) : y2, max(x1, 0) : x2] = z
        if rng.random() < s.false_positive_rate and self.objects:
            cls = self.objects[int(rng.integers(len(self.objects)))].cls
            x, y = rng.uniform(0, k.width - 40), rng.uniform(0, k.height - 40)
            dets.append(Detection(np.array([x, y, x + 30, y + 30]), cls, 0.4, track_id=None))
        return dets, depth


def _box(
    obj: WorldObject, pose: Pose, k: CameraIntrinsics, max_range: float
) -> tuple[np.ndarray, float] | None:
    centre = to_camera(pose, np.mean(obj.corners(), axis=0))
    if not 0.5 < centre[2] < max_range:
        return None
    px = [project_to_pixel(to_camera(pose, c), k) for c in obj.corners()]
    if any(p is None for p in px):
        return None
    xs = [p[0] for p in px if p is not None]
    ys = [p[1] for p in px if p is not None]
    box = np.array([min(xs), min(ys), max(xs), max(ys)])
    if box[2] < 0 or box[3] < 0 or box[0] >= k.width or box[1] >= k.height:
        return None
    return box, float(centre[2])


def frames(
    detector: ScriptedDetector, times: Sequence[float], camera_id: str = "cam0"
) -> Iterator[Frame]:
    """Blank frames at ``times`` (with the rendered depth image when enabled)."""
    k = detector.intrinsics
    blank = np.zeros((k.height, k.width, 3), np.uint8)
    for t in times:
        # Render once: the detector returns these boxes and the depth image matches them.
        pose = detector.poses.pose_at(t)
        dets, depth = ([], None) if pose is None else detector.render(pose, t)
        detector._cache[t] = dets
        yield Frame(blank, t, camera_id, k, depth)


class FrameList:
    """A ``FrameSource`` over pre-built frames."""

    def __init__(self, items: Iterator[Frame]) -> None:
        self._items = items

    def frames(self) -> Iterator[Frame]:
        yield from self._items

    def close(self) -> None:
        pass


# --- photo "visits" (people / pets in front of a fixed camera) --------------------------


@dataclass(frozen=True)
class Visit:
    """Somebody (``who``) stands in front of the camera for a few frames."""

    who: str
    image: np.ndarray


class PhotoVisitDetector:
    """A ``Detector`` for visit streams built by :func:`visit_frames`: each visit is one
    photo shown for several frames, detected as one whole-image box with its own track."""

    def __init__(self, cls: str) -> None:
        self.cls = cls
        self.boxes: dict[float, Detection] = {}

    @property
    def class_names(self) -> Sequence[str]:
        return [self.cls]

    def reset(self) -> None:
        pass

    def detect(self, frame: Frame) -> list[Detection]:
        det = self.boxes.get(frame.timestamp)
        return [] if det is None else [det]


def visit_frames(
    visits: Sequence[Visit],
    detector: PhotoVisitDetector,
    *,
    t0: float = 0.0,
    frames_per_visit: int = 6,
    fps: float = 5.0,
    gap_s: float = 5.0,
) -> tuple[list[Frame], dict[float, int]]:
    """Frames for ``visits`` (an empty frame after each, so the visitor is reported lost)
    and a map timestamp -> visit index."""
    out: list[Frame] = []
    which: dict[float, int] = {}
    t = t0
    m = 8  # the subject fills the photo: keep its box off the image border
    for i, v in enumerate(visits):
        h, w = v.image.shape[:2]
        image = np.pad(v.image, ((m, m), (m, m), (0, 0)), mode="edge")
        box = np.array([m, m, m + w, m + h], dtype=np.float64)
        for _ in range(frames_per_visit):
            detector.boxes[t] = Detection(box, detector.cls, 0.9, track_id=i + 1)
            which[t] = i
            out.append(Frame(image, t))
            t += 1.0 / fps
        t += gap_s
        out.append(Frame(np.zeros_like(image), t))  # nobody there
        t += 1.0 / fps
    return out, which
