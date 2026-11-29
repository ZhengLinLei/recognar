"""Synthetic data for tests and offline smoke benchmarks.

* ``synthetic_embeddings`` - identity embeddings with controllable intra / inter-class spread.
* ``make_scenario`` - multi-session MOT ground truth where identities leave and re-enter
  (within a session and across sessions) and get briefly occluded.
* ``ScriptedTracker`` - a ``Detector`` that replays ground truth like YOLO + ByteTrack would:
  occluded boxes are missed, and a track unseen for more than ``max_age_frames`` comes back
  with a *new* short-term ``track_id``.
* ``SyntheticFrameSource`` - frames for a session; each identity is drawn as a box of its
  own colour (plus noise), so an appearance embedder has something to re-identify.

Everything is deterministic given ``seed`` and runs offline in CI.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from eval.metrics.tracking import MotData
from recognar.core.types import Detection, Frame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


# --- embeddings -------------------------------------------------------------------------


def synthetic_embeddings(
    num_ids: int,
    samples_per_id: int,
    dim: int = 128,
    intra_spread: float = 0.3,
    inter_spread: float = 1.0,
    seed: int = 0,
    label_offset: int = 0,
    num_cams: int = 1,
) -> tuple[npt.NDArray[np.float32], IntArray, IntArray]:
    """``(embeddings, labels, cams)``. Embeddings are L2-normalised float32.

    Class centres are ``normalize(base + inter_spread * z_k)`` around a shared ``base``
    direction (small ``inter_spread`` = identities look alike); samples are
    ``normalize(centre + intra_spread * n)`` with ``n`` unit-variance noise scaled by
    ``1/sqrt(dim)`` (larger ``intra_spread`` = harder).
    """
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(dim) / np.sqrt(dim)
    centres = base + inter_spread * rng.standard_normal((num_ids, dim)) / np.sqrt(dim)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    labels = np.repeat(np.arange(num_ids, dtype=np.int64), samples_per_id) + label_offset
    noise = rng.standard_normal((num_ids * samples_per_id, dim)) / np.sqrt(dim)
    emb = centres[labels - label_offset] + intra_spread * noise
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cams = rng.integers(0, num_cams, size=len(labels)).astype(np.int64)
    return emb.astype(np.float32), labels, cams


# --- MOT scenarios ----------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticSession:
    name: str
    gt: MotData
    hidden: npt.NDArray[np.bool_]
    """Per GT row: occluded, i.e. annotated but invisible to the detector."""

    fps: float
    start_time: float
    num_frames: int
    image_size: tuple[int, int] = (320, 240)
    """(width, height)."""


@dataclass(frozen=True)
class ScenarioConfig:
    num_identities: int = 6
    num_sessions: int = 3
    frames_per_session: int = 300
    fps: float = 10.0
    visits_per_session: int = 2
    visit_frames: int = 40
    presence_prob: float = 0.8
    """Probability that an identity appears in a given session (at least once overall)."""

    occlusion_prob: float = 0.3
    """Per visit, probability of one short occlusion."""

    occlusion_frames: int = 4
    min_absence_s: float = 8.0
    """Minimum time between two visits of one identity within a session."""

    session_gap_s: float = 24 * 3600.0
    """Robot-clock time between session starts (e.g. one per day)."""

    image_size: tuple[int, int] = (320, 240)
    box_size: tuple[int, int] = (24, 48)
    seed: int = 0


def make_scenario(cfg: ScenarioConfig | None = None) -> list[SyntheticSession]:
    """Sessions where each identity makes ``visits_per_session`` separate visits.

    Visit ``v`` starts within the first ``period - visit_frames - min_absence`` frames of
    slot ``v`` (``period = frames_per_session / visits_per_session``), so two visits of one
    identity are always at least ``min_absence_s`` apart. Each visit walks horizontally
    across the image in a random lane.
    """
    c = cfg or ScenarioConfig()
    period = c.frames_per_session // c.visits_per_session
    gap_frames = int(np.ceil(c.min_absence_s * c.fps))
    slack = period - c.visit_frames - gap_frames
    if slack < 0:
        raise ValueError("visits plus min_absence_s do not fit in a session")
    rng = np.random.default_rng(c.seed)
    width, height = c.image_size
    bw, bh = c.box_size

    presence = rng.random((c.num_sessions, c.num_identities)) < c.presence_prob
    for i in range(c.num_identities):  # everyone appears at least once
        if not presence[:, i].any():
            presence[rng.integers(c.num_sessions), i] = True

    sessions: list[SyntheticSession] = []
    for s in range(c.num_sessions):
        rows: list[list[float]] = []
        hidden: list[bool] = []
        for i in range(c.num_identities):
            if not presence[s, i]:
                continue
            gt_id = i + 1
            for v in range(c.visits_per_session):
                start = v * period + int(rng.integers(0, slack + 1))
                y = float(rng.uniform(0, height - bh))
                left_to_right = bool(rng.integers(0, 2))
                occ_start = -1
                if rng.random() < c.occlusion_prob:
                    occ_start = int(rng.integers(5, max(6, c.visit_frames - c.occlusion_frames)))
                for k in range(c.visit_frames):
                    frac = k / max(1, c.visit_frames - 1)
                    x = frac * (width - bw) if left_to_right else (1 - frac) * (width - bw)
                    rows.append([start + k + 1, gt_id, x, y, bw, bh, 1, 1, 1])
                    hidden.append(occ_start <= k < occ_start + c.occlusion_frames)
        sessions.append(
            SyntheticSession(
                name=f"session{s}",
                gt=MotData.from_rows(rows),
                hidden=np.asarray(hidden, dtype=bool),
                fps=c.fps,
                start_time=s * c.session_gap_s,
                num_frames=c.frames_per_session,
                image_size=c.image_size,
            )
        )
    return sessions


# --- scripted detector + tracker ----------------------------------------------------------


@dataclass
class ScriptedTracker:
    """Replays GT boxes as ``Detection``s with tracker-like short-term ids.

    Implements the ``Detector`` protocol. ``first_track_id`` lets a benchmark either restart
    ids at 1 every session (like a freshly started ByteTrack) or keep them globally unique.
    """

    gt: MotData
    fps: float
    start_time: float = 0.0
    cls: str = "person"
    hidden: npt.NDArray[np.bool_] | None = None
    max_age_frames: int = 10
    first_track_id: int = 1
    score: float = 0.9
    _by_frame: dict[int, list[tuple[int, FloatArray]]] = field(init=False, repr=False)
    _last_seen: dict[int, tuple[int, int]] = field(init=False, repr=False)
    _next_id: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        xyxy = self.gt.boxes.copy()
        xyxy[:, 2:] += xyxy[:, :2]
        visible = np.ones(len(self.gt), dtype=bool) if self.hidden is None else ~self.hidden
        self._by_frame = {}
        for r in np.flatnonzero(visible):
            self._by_frame.setdefault(int(self.gt.frames[r]), []).append(
                (int(self.gt.ids[r]), xyxy[r])
            )
        self.reset()

    @property
    def class_names(self) -> Sequence[str]:
        return [self.cls]

    def frame_index(self, timestamp: float) -> int:
        return round((timestamp - self.start_time) * self.fps) + 1

    def detect(self, frame: Frame) -> list[Detection]:
        f = self.frame_index(frame.timestamp)
        out: list[Detection] = []
        for gt_id, box in self._by_frame.get(f, []):
            last = self._last_seen.get(gt_id)
            if last is None or f - last[0] > self.max_age_frames:
                track = self._next_id
                self._next_id += 1
            else:
                track = last[1]
            self._last_seen[gt_id] = (f, track)
            out.append(
                Detection(bbox_xyxy=box.copy(), cls=self.cls, score=self.score, track_id=track)
            )
        return out

    def reset(self) -> None:
        self._last_seen = {}
        self._next_id = self.first_track_id


# --- frames -----------------------------------------------------------------------------


def identity_colour(gt_id: int) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(1000 + gt_id)
    return rng.integers(40, 256, size=3).astype(np.uint8)


class SyntheticFrameSource:
    """``FrameSource`` for a ``SyntheticSession``; boxes are filled with the identity's
    colour (plus noise) when ``render`` is set, else frames are black."""

    def __init__(
        self,
        session: SyntheticSession,
        camera_id: str = "cam0",
        render: bool = True,
        noise: float = 8.0,
        seed: int = 0,
    ) -> None:
        self.session = session
        self.camera_id = camera_id
        self.render = render
        self.noise = noise
        self._rng = np.random.default_rng(seed)
        self._by_frame = session.gt.by_frame()

    def frames(self) -> Iterator[Frame]:
        width, height = self.session.image_size
        for f in range(1, self.session.num_frames + 1):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            if self.render and f in self._by_frame:
                ids, boxes = self._by_frame[f]
                for gid, (x1, y1, x2, y2) in zip(ids, boxes, strict=True):
                    xa, ya = max(0, int(x1)), max(0, int(y1))
                    xb, yb = min(width, int(x2)), min(height, int(y2))
                    if xb <= xa or yb <= ya:
                        continue
                    patch = identity_colour(int(gid)).astype(np.float64) + self._rng.normal(
                        0.0, self.noise, size=(yb - ya, xb - xa, 3)
                    )
                    img[ya:yb, xa:xb] = np.clip(patch, 0, 255).astype(np.uint8)
            yield Frame(
                image=img,
                timestamp=self.session.start_time + (f - 1) / self.session.fps,
                camera_id=self.camera_id,
            )

    def close(self) -> None:
        pass
