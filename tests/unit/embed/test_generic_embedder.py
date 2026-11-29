"""GenericEmbedder: protocol conformance, class selection, cropping, quality, batching."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import pytest

from recognar.core.interfaces import Embedder
from recognar.core.types import Detection, Frame, Modality
from recognar.embed.generic import (
    ColorHistogramBackbone,
    F32Array,
    GenericBackbone,
    GenericEmbedder,
    GenericEmbedderSettings,
    NeuralSettings,
    ObjectCrop,
    extract_crop,
    letterbox,
    pool_features,
    preprocess_batch,
)


def _textured_frame(seed: int = 0) -> Frame:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    return Frame(image=img, timestamp=1.0)


def _det(box: Sequence[float], cls: str = "suitcase", mask: np.ndarray | None = None) -> Detection:
    return Detection(bbox_xyxy=np.asarray(box, dtype=np.float64), cls=cls, score=0.8, mask=mask)


class CountingBackbone:
    """Records batch sizes; feature = mean colour of the crop + crop index."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    @property
    def name(self) -> str:
        return "counting@1"

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        self.batches.append(len(crops))
        return np.asarray(
            [[*c.image.reshape(-1, 3).mean(axis=0), 1.0] for c in crops], dtype=np.float32
        )


class ZeroBackbone:
    @property
    def name(self) -> str:
        return "zero@1"

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        return np.zeros((len(crops), 4), dtype=np.float32)


def test_protocol_conformance() -> None:
    embedder = GenericEmbedder()
    assert isinstance(embedder, Embedder)
    assert isinstance(ColorHistogramBackbone(), GenericBackbone)
    assert embedder.modality is Modality.GENERIC
    assert embedder.model_name == "hsvhist@1"


def test_supports_allow_and_deny_lists() -> None:
    default = GenericEmbedder()
    assert default.supports("suitcase") and default.supports("robot")
    assert not default.supports("person")
    allow = GenericEmbedder(
        settings=GenericEmbedderSettings(allow_classes=("cart", "person"), deny_classes=("person",))
    )
    assert allow.supports("cart")
    assert not allow.supports("suitcase")
    assert not allow.supports("person")  # deny wins
    everything = GenericEmbedder(settings=GenericEmbedderSettings(deny_classes=()))
    assert everything.supports("person")


def test_empty_input() -> None:
    assert GenericEmbedder().embed(_textured_frame(), []) == []


def test_none_handling_keeps_alignment() -> None:
    frame = _textured_frame()
    dets = [
        _det([10, 10, 90, 120]),
        _det([10, 10, 20, 20]),  # too small
        _det([100, 30, 200, 150], cls="person"),  # unsupported class
        _det([400, 300, 500, 400]),  # fully outside the frame
        _det([150, 40, 260, 200]),
    ]
    out = GenericEmbedder().embed(frame, dets)
    assert len(out) == len(dets)
    assert [e is None for e in out] == [False, True, True, True, False]
    for e in out:
        if e is not None:
            assert e.vector.dtype == np.float32
            assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-5
            assert e.modality is Modality.GENERIC and e.model == "hsvhist@1"


def test_zero_features_yield_none() -> None:
    out = GenericEmbedder(backbone=ZeroBackbone()).embed(_textured_frame(), [_det([0, 0, 50, 50])])
    assert out == [None]


def test_batching_matches_single_calls() -> None:
    frame = _textured_frame(3)
    rng = np.random.default_rng(1)
    dets = []
    for _ in range(7):
        x, y = rng.integers(0, 200), rng.integers(0, 140)
        dets.append(_det([x, y, x + 60 + rng.integers(0, 50), y + 60 + rng.integers(0, 40)]))
    backbone = CountingBackbone()
    batched = GenericEmbedder(backbone, GenericEmbedderSettings(batch_size=3)).embed(frame, dets)
    assert backbone.batches == [3, 3, 1]
    single = [GenericEmbedder(CountingBackbone()).embed(frame, [d])[0] for d in dets]
    for a, b in zip(batched, single, strict=True):
        assert a is not None and b is not None
        np.testing.assert_allclose(a.vector, b.vector, atol=1e-6)
        assert a.quality == pytest.approx(b.quality)
    # Histogram backbone: batched == single too.
    hist = GenericEmbedder(settings=GenericEmbedderSettings(batch_size=2))
    for a, d in zip(hist.embed(frame, dets), dets, strict=True):
        (b,) = GenericEmbedder().embed(frame, [d])
        assert a is not None and b is not None
        np.testing.assert_allclose(a.vector, b.vector, atol=1e-6)


def test_backbone_row_count_mismatch_raises() -> None:
    class Bad(CountingBackbone):
        def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
            return np.ones((len(crops) + 1, 3), dtype=np.float32)

    with pytest.raises(RuntimeError):
        GenericEmbedder(Bad()).embed(_textured_frame(), [_det([0, 0, 50, 50])])


def test_quality_size_blur_truncation() -> None:
    frame = _textured_frame()
    s = GenericEmbedderSettings()
    big = extract_crop(frame, _det([50, 50, 200, 200]), s)
    small = extract_crop(frame, _det([50, 50, 90, 90]), s)
    edge = extract_crop(frame, _det([0, 50, 150, 200]), s)
    corner = extract_crop(frame, _det([0, 0, 150, 150]), s)
    assert big is not None and small is not None and edge is not None and corner is not None
    assert big.quality == pytest.approx(1.0)
    assert small.quality < big.quality
    assert edge.quality == pytest.approx(s.truncation_penalty)
    assert corner.quality == pytest.approx(s.truncation_penalty**2)

    blurred = Frame(image=cv2.GaussianBlur(frame.image, (0, 0), 4.0), timestamp=0.0)
    soft = extract_crop(blurred, _det([50, 50, 200, 200]), s)
    assert soft is not None and soft.quality < 0.5 * big.quality

    flat = Frame(image=np.full((240, 320, 3), 128, dtype=np.uint8), timestamp=0.0)
    blank = extract_crop(flat, _det([50, 50, 200, 200]), s)
    assert blank is not None and blank.quality == 0.0


def test_crop_mask_resizing_and_rejection() -> None:
    frame = _textured_frame()
    s = GenericEmbedderSettings()
    # Model-resolution mask (half size) is resized to the frame.
    mask = np.zeros((120, 160), dtype=bool)
    mask[25:50, 25:50] = True
    crop = extract_crop(frame, _det([50, 50, 100, 100], mask=mask), s)
    assert crop is not None and crop.mask is not None
    assert crop.mask.shape == crop.image.shape[:2]
    assert crop.mask.mean() > 0.9
    # Nearly empty mask is ignored; use_mask=False ignores it too.
    tiny = np.zeros((240, 320), dtype=bool)
    tiny[60, 60] = True
    crop2 = extract_crop(frame, _det([50, 50, 100, 100], mask=tiny), s)
    assert crop2 is not None and crop2.mask is None
    off = GenericEmbedderSettings(use_mask=False)
    crop3 = extract_crop(frame, _det([50, 50, 100, 100], mask=mask), off)
    assert crop3 is not None and crop3.mask is None


def test_context_pad_is_clipped_to_frame() -> None:
    crop = extract_crop(
        _textured_frame(), _det([0, 0, 100, 100]), GenericEmbedderSettings(context_pad=0.2)
    )
    assert crop is not None and crop.image.shape == (120, 120, 3)


def test_settings_validation() -> None:
    with pytest.raises(ValueError):
        GenericEmbedderSettings(min_crop_px=50, good_crop_px=20)
    with pytest.raises(ValueError):
        GenericEmbedderSettings(unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        NeuralSettings(pooling="cls", num_prefix_tokens=0)


def test_letterbox_and_preprocess() -> None:
    img = np.full((50, 100, 3), 255, dtype=np.uint8)
    out = letterbox(img, (28, 28), (1, 2, 3))
    assert out.shape == (28, 28, 3)
    assert tuple(out[0, 0]) == (1, 2, 3)
    assert tuple(out[14, 14]) == (255, 255, 255)
    settings = NeuralSettings(input_size=(28, 28))
    mask = np.zeros((50, 100), dtype=bool)
    batch = preprocess_batch([ObjectCrop(img, mask, 1.0)], settings)
    assert batch.shape == (1, 3, 28, 28) and batch.dtype == np.float32
    # Everything is background -> mean colour -> ~0 after normalisation.
    assert float(np.abs(batch).max()) < 0.03


def test_pool_features_modes() -> None:
    rng = np.random.default_rng(0)
    tokens = rng.standard_normal((2, 5, 4)).astype(np.float32)
    s = NeuralSettings()
    np.testing.assert_array_equal(pool_features(tokens, s), tokens[:, 0])
    mean = pool_features(tokens, s.model_copy(update={"pooling": "mean"}))
    np.testing.assert_allclose(mean, tokens[:, 1:].mean(axis=1), rtol=1e-6)
    gem = pool_features(tokens, s.model_copy(update={"pooling": "gem"}))
    assert gem.shape == (2, 4) and np.all(gem > 0)
    both = pool_features(tokens, s.model_copy(update={"pooling": "cls_gem"}))
    assert both.shape == (2, 8)
    glob = rng.standard_normal((2, 7)).astype(np.float32)
    np.testing.assert_array_equal(pool_features(glob, s), glob)
    fmap = np.abs(rng.standard_normal((2, 6, 3, 3))).astype(np.float32)
    assert pool_features(fmap, s.model_copy(update={"pooling": "gem"})).shape == (2, 6)
    with pytest.raises(ValueError):
        pool_features(fmap, s)  # no CLS token in a CNN feature map
