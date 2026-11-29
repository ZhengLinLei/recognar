from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from recognar.core.interfaces import Embedder
from recognar.core.types import Detection, Frame, Modality
from recognar.embed.person_body import (
    BodyReidBackend,
    PersonBodyEmbedder,
    PersonBodySettings,
    preprocess_reid,
)

pytest.importorskip("cv2")


class ColourBackend:
    """Fake: embedding = mean colour of the crop + constant."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    @property
    def model_name(self) -> str:
        return "fake-reid@1"

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        self.calls.append(len(crops))
        return np.stack([np.r_[c.reshape(-1, 3).mean(0), 10.0] for c in crops])


def _frame() -> Frame:
    rng = np.random.default_rng(0)
    return Frame(image=rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), timestamp=0.0)


def _det(x1: float, y1: float, x2: float, y2: float, cls: str = "person") -> Detection:
    return Detection(bbox_xyxy=np.array([x1, y1, x2, y2]), cls=cls, score=0.9)


def test_protocol_conformance() -> None:
    backend = ColourBackend()
    assert isinstance(backend, BodyReidBackend)
    emb = PersonBodyEmbedder(backend)
    assert isinstance(emb, Embedder)
    assert emb.modality is Modality.BODY
    assert emb.model_name == "fake-reid@1"
    assert emb.supports("person") and not emb.supports("cat")


def test_single_batch_and_none_handling() -> None:
    backend = ColourBackend()
    emb = PersonBodyEmbedder(backend)
    dets = [
        _det(100, 50, 180, 250),
        _det(300, 40, 390, 260),
        _det(10, 10, 20, 30),  # too small
        _det(400, 100, 480, 300, cls="dog"),
        _det(200, 100, 280, 300),
    ]
    out = emb.embed(_frame(), dets)
    assert len(out) == 5
    assert [o is None for o in out] == [False, False, True, True, False]
    assert backend.calls == [3]
    for e in out:
        if e is not None:
            assert e.vector.dtype == np.float32
            assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-5
            assert e.modality is Modality.BODY
            assert 0.0 < e.quality <= 1.0


def test_empty_and_low_quality() -> None:
    backend = ColourBackend()
    emb = PersonBodyEmbedder(backend)
    assert emb.embed(_frame(), []) == []
    flat = Frame(image=np.zeros((480, 640, 3), np.uint8), timestamp=0.0)
    assert emb.embed(flat, [_det(100, 50, 180, 250)]) == [None]
    assert backend.calls == []
    strict = PersonBodyEmbedder(backend, PersonBodySettings(min_quality=0.99))
    assert strict.embed(_frame(), [_det(0, 0, 200, 200)]) == [None]


def test_flip_augment_and_embed_crops() -> None:
    backend = ColourBackend()
    emb = PersonBodyEmbedder(backend, PersonBodySettings(flip_augment=True))
    crops = [np.full((256, 128, 3), v, np.uint8) for v in (10, 200)]
    vecs = emb.embed_crops(crops)
    assert vecs.shape == (2, 4)
    assert backend.calls == [4]
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-6)


def test_bad_backend_output_raises() -> None:
    class Broken(ColourBackend):
        def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((1, 4))

    with pytest.raises(ValueError):
        PersonBodyEmbedder(Broken()).embed_crops([np.zeros((10, 10, 3), np.uint8)] * 2)


def test_preprocess_reid_imagenet() -> None:
    crop = np.zeros((300, 100, 3), np.uint8)
    crop[..., 2] = 255  # pure red in BGR
    batch = preprocess_reid([crop, crop])
    assert batch.shape == (2, 3, 256, 128)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(batch[0, 0], (1.0 - 0.485) / 0.229, rtol=1e-5)  # R channel
    np.testing.assert_allclose(batch[0, 1], (0.0 - 0.456) / 0.224, rtol=1e-5)
    np.testing.assert_allclose(batch[0, 2], (0.0 - 0.406) / 0.225, rtol=1e-5)
