from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from recognar.core.interfaces import Embedder
from recognar.core.types import Detection, Frame, Modality
from recognar.embed._crops import ARCFACE_TEMPLATE_112
from recognar.embed.face import (
    FaceBox,
    FaceDetector,
    FaceEmbedder,
    FaceEmbedderSettings,
    FaceRecognizer,
    head_region,
)

pytest.importorskip("cv2")


class CentreFaceDetector:
    """Fake: one frontal face in the centre of every image, ``frac`` of its width."""

    def __init__(self, frac: float = 0.6, score: float = 0.9, empty: bool = False) -> None:
        self.frac, self.score, self.empty = frac, score, empty
        self.calls: list[int] = []

    @property
    def name(self) -> str:
        return "fake-det"

    def detect(self, images: Sequence[np.ndarray]) -> list[list[FaceBox]]:
        self.calls.append(len(images))
        out: list[list[FaceBox]] = []
        for img in images:
            if self.empty:
                out.append([])
                continue
            h, w = img.shape[:2]
            side = self.frac * min(h, w)
            x1, y1 = (w - side) / 2, (h - side) / 2
            lms = ARCFACE_TEMPLATE_112 / 112.0 * side + np.array([x1, y1])
            out.append([FaceBox(np.array([x1, y1, x1 + side, y1 + side]), self.score, lms)])
        return out


class MeanRecognizer:
    """Fake: embedding = per-channel means + a constant (deterministic, non-zero)."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    @property
    def model_name(self) -> str:
        return "fake-rec@1"

    @property
    def input_size(self) -> int:
        return 112

    def embed(self, faces: Sequence[np.ndarray]) -> np.ndarray:
        self.calls.append(len(faces))
        return np.stack([np.r_[f.reshape(-1, 3).mean(0), 1.0, 2.0] for f in faces])


def _frame(h: int = 480, w: int = 640) -> Frame:
    img = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Frame(image=img, timestamp=0.0)


def _person(
    x1: float, y1: float, x2: float, y2: float, cls: str = "person", **kw: object
) -> Detection:
    return Detection(bbox_xyxy=np.array([x1, y1, x2, y2]), cls=cls, score=0.9, **kw)  # type: ignore[arg-type]


def test_protocol_conformance() -> None:
    det, rec = CentreFaceDetector(), MeanRecognizer()
    assert isinstance(det, FaceDetector)
    assert isinstance(rec, FaceRecognizer)
    emb = FaceEmbedder(det, rec)
    assert isinstance(emb, Embedder)
    assert emb.modality is Modality.FACE
    assert emb.model_name == "fake-rec@1"
    assert emb.supports("person")
    assert not emb.supports("dog")


def test_batches_and_returns_one_entry_per_detection() -> None:
    det, rec = CentreFaceDetector(), MeanRecognizer()
    emb = FaceEmbedder(det, rec)
    dets = [
        _person(100, 20, 260, 460),
        _person(300, 20, 460, 460),
        _person(500, 20, 520, 40, cls="dog"),  # unsupported class
        _person(10, 10, 14, 30),  # far too small for a face
    ]
    out = emb.embed(_frame(), dets)
    assert len(out) == 4
    assert out[0] is not None and out[1] is not None
    assert out[2] is None and out[3] is None
    assert det.calls == [2]  # one detector call for all head regions
    assert rec.calls == [2]  # one recogniser call for all faces
    for e in (out[0], out[1]):
        assert e.vector.dtype == np.float32
        assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-5
        assert e.modality is Modality.FACE
        assert e.model == "fake-rec@1"
        assert 0.3 <= e.quality <= 1.0


def test_empty_inputs() -> None:
    det, rec = CentreFaceDetector(), MeanRecognizer()
    emb = FaceEmbedder(det, rec)
    assert emb.embed(_frame(), []) == []
    assert det.calls == [] and rec.calls == []


def test_no_face_found() -> None:
    det, rec = CentreFaceDetector(empty=True), MeanRecognizer()
    out = FaceEmbedder(det, rec).embed(_frame(), [_person(100, 20, 260, 460)])
    assert out == [None]
    assert rec.calls == []


def test_face_too_small_or_low_quality() -> None:
    small = FaceEmbedder(CentreFaceDetector(frac=0.1), MeanRecognizer())
    assert small.embed(_frame(), [_person(100, 20, 260, 460)]) == [None]
    strict = FaceEmbedder(
        CentreFaceDetector(score=0.2),
        MeanRecognizer(),
        FaceEmbedderSettings(min_quality=0.9),
    )
    assert strict.embed(_frame(), [_person(100, 20, 260, 460)]) == [None]
    flat = Frame(image=np.full((480, 640, 3), 80, np.uint8), timestamp=0.0)
    assert FaceEmbedder(CentreFaceDetector(), MeanRecognizer()).embed(
        flat, [_person(100, 20, 260, 460)]
    ) == [None]


def _kpts(nose_vis: float, eye_vis: float, at: tuple[float, float] = (180.0, 60.0)) -> np.ndarray:
    k = np.zeros((17, 3))
    x, y = at
    k[0] = [x, y, nose_vis]
    k[1] = [x + 8, y - 6, eye_vis]
    k[2] = [x - 8, y - 6, eye_vis]
    k[3] = [x + 16, y, 0.9]
    k[4] = [x - 16, y, 0.9]
    return k


def test_keypoints_gate_back_of_head() -> None:
    det, rec = CentreFaceDetector(), MeanRecognizer()
    emb = FaceEmbedder(det, rec)
    back = _person(100, 20, 260, 460, keypoints=_kpts(0.1, 0.1))
    front = _person(300, 20, 460, 460, keypoints=_kpts(0.95, 0.95, at=(380.0, 60.0)))
    out = emb.embed(_frame(), [back, front])
    assert out[0] is None and out[1] is not None
    assert det.calls == [1]  # the back-of-head person never reaches the detector


def test_head_region_from_keypoints_and_fallback() -> None:
    cfg = FaceEmbedderSettings()
    with_kp = _person(100, 20, 260, 460, keypoints=_kpts(0.9, 0.9))
    box = head_region(with_kp, 640, 480, cfg)
    assert box is not None
    x1, y1, x2, y2 = box
    assert x1 <= 180 <= x2 and y1 <= 60 <= y2
    assert y2 < 200  # only the head, not the whole body
    plain = _person(100, 20, 260, 460)
    box2 = head_region(plain, 640, 480, cfg)
    assert box2 is not None
    assert box2[1] <= 20 and box2[3] < 460 * 0.6  # top part of the bbox
    no_kp_cfg = FaceEmbedderSettings(use_keypoints=False)
    assert head_region(_person(100, 20, 260, 460, keypoints=_kpts(0, 0)), 640, 480, no_kp_cfg)


def test_face_outside_person_box_is_ignored() -> None:
    class OffsetDetector(CentreFaceDetector):
        def detect(self, images: Sequence[np.ndarray]) -> list[list[FaceBox]]:
            res = super().detect(images)
            return [[f.shifted(-1000.0, 0.0) for f in faces] for faces in res]

    out = FaceEmbedder(OffsetDetector(), MeanRecognizer()).embed(
        _frame(), [_person(100, 20, 260, 460)]
    )
    assert out == [None]


def test_flip_augment_doubles_recogniser_batch() -> None:
    rec = MeanRecognizer()
    emb = FaceEmbedder(CentreFaceDetector(), rec, FaceEmbedderSettings(flip_augment=True))
    out = emb.embed(_frame(), [_person(100, 20, 260, 460)])
    assert out[0] is not None
    assert rec.calls == [2]
    assert abs(float(np.linalg.norm(out[0].vector)) - 1.0) < 1e-5


def test_embed_image() -> None:
    emb = FaceEmbedder(CentreFaceDetector(), MeanRecognizer())
    img = np.random.default_rng(3).integers(0, 256, (250, 250, 3), dtype=np.uint8)
    e = emb.embed_image(img)
    assert e is not None and e.model == "fake-rec@1"
    assert FaceEmbedder(CentreFaceDetector(empty=True), MeanRecognizer()).embed_image(img) is None


def test_bad_recogniser_output_raises() -> None:
    class Broken(MeanRecognizer):
        def embed(self, faces: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((len(faces) + 1, 4))

    with pytest.raises(ValueError):
        FaceEmbedder(CentreFaceDetector(), Broken()).embed(_frame(), [_person(100, 20, 260, 460)])
