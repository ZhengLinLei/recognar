from __future__ import annotations

import numpy as np
import pytest

from recognar.embed._pet_preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeMode,
    crop,
    expand_box,
    quality_score,
    resize_crop,
    sharpness,
    to_batch,
)


def test_expand_box_margin_and_clip() -> None:
    box = expand_box(np.array([100.0, 100.0, 200.0, 150.0]), 0.1, (480, 640))
    assert box == (90, 95, 210, 155)
    clipped = expand_box(np.array([0.0, 0.0, 50.0, 50.0]), 0.5, (40, 640))
    assert clipped == (0, 0, 75, 40)


def test_expand_box_square() -> None:
    box = expand_box(np.array([100.0, 100.0, 200.0, 140.0]), 0.0, (480, 640), square=True)
    assert box is not None
    x1, y1, x2, y2 = box
    assert x2 - x1 == y2 - y1 == 100


def test_expand_box_outside_image_is_none() -> None:
    assert expand_box(np.array([700.0, 10.0, 800.0, 50.0]), 0.1, (480, 640)) is None


@pytest.mark.parametrize("mode", ["letterbox", "stretch"])
@pytest.mark.parametrize("hw", [(10, 300), (300, 10), (224, 224), (500, 700)])
def test_resize_crop_shape(mode: ResizeMode, hw: tuple[int, int]) -> None:
    img = np.full((*hw, 3), 200, dtype=np.uint8)
    out = resize_crop(img, (224, 112), mode)
    assert out.shape == (224, 112, 3)
    assert out.dtype == np.uint8


def test_letterbox_pads_with_value() -> None:
    img = np.full((50, 100, 3), 255, dtype=np.uint8)
    out = resize_crop(img, (100, 100), "letterbox", pad_value=(1, 2, 3))
    assert out[0, 0].tolist() == [1, 2, 3]
    assert out[50, 50].tolist() == [255, 255, 255]
    assert out[99, 99].tolist() == [1, 2, 3]


def test_resize_empty_crop_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        resize_crop(np.zeros((0, 5, 3), dtype=np.uint8), (8, 8))


def test_to_batch_layout_and_normalisation() -> None:
    a = np.zeros((8, 6, 3), dtype=np.uint8)
    a[..., 2] = 255  # pure red in BGR
    batch = to_batch([a, a, a])
    assert batch.shape == (3, 3, 8, 6)
    assert batch.dtype == np.float32
    expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    expected_b = (0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
    assert batch[0, 0, 0, 0] == pytest.approx(expected_r, rel=1e-5)
    assert batch[0, 2, 0, 0] == pytest.approx(expected_b, rel=1e-5)
    with pytest.raises(ValueError):
        to_batch([])


def test_crop_is_contiguous_copy_of_region() -> None:
    img = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
    c = crop(img, (2, 3, 5, 7))
    assert c.shape == (4, 3, 3)
    assert c.flags["C_CONTIGUOUS"]
    assert np.array_equal(c, img[3:7, 2:5])


def test_sharpness_orders_sharp_over_flat() -> None:
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert sharpness(noisy) > sharpness(flat)
    assert sharpness(flat) == 0.0
    assert sharpness(np.zeros((2, 2, 3), dtype=np.uint8)) == 0.0


def test_quality_score_size_blur_border() -> None:
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    flat = np.full((200, 200, 3), 128, dtype=np.uint8)
    hw = (480, 640)
    big = np.array([100.0, 100.0, 300.0, 300.0])
    small = np.array([100.0, 100.0, 140.0, 140.0])
    border = np.array([0.0, 100.0, 200.0, 300.0])
    q_big = quality_score(sharp, big, hw, 32, 128, 100)
    assert q_big == pytest.approx(1.0)
    assert quality_score(sharp, small, hw, 32, 128, 100) < q_big
    assert quality_score(flat, big, hw, 32, 128, 100) == pytest.approx(0.1)
    assert quality_score(sharp, border, hw, 32, 128, 100) == pytest.approx(0.8)
    assert quality_score(sharp, np.array([0.0, 0.0, 10.0, 10.0]), hw, 32, 128, 100) == 0.0
