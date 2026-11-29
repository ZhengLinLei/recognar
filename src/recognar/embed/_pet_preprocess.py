"""Crop, resize and quality heuristics for the pet embedders (pure numpy + OpenCV).

Kept separate from ``pet.py`` so it can be tested without any model backend. The quality
heuristics are deliberately simple and local to WP-D (WP-C owns ``embed/quality.py``); the
integrator may later swap them for the shared implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from recognar.core.types import FloatArray, ImageArray

ResizeMode = Literal["letterbox", "stretch"]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def expand_box(
    bbox_xyxy: FloatArray,
    margin: float,
    image_hw: tuple[int, int],
    square: bool = False,
) -> tuple[int, int, int, int] | None:
    """Grow a box by ``margin`` (fraction of its size per side) and clip it to the image.

    With ``square=True`` the shorter side is grown to match the longer one first (keeps
    the animal centred, avoids extreme aspect ratios for ViTs). Returns integer
    ``(x1, y1, x2, y2)`` with ``x2 > x1`` and ``y2 > y1``, or None if the clipped box is
    empty.
    """
    h, w = image_hw
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if square:
        bw = bh = max(bw, bh)
    bw *= 1.0 + 2.0 * margin
    bh *= 1.0 + 2.0 * margin
    ix1 = max(0, int(np.floor(cx - bw / 2.0)))
    iy1 = max(0, int(np.floor(cy - bh / 2.0)))
    ix2 = min(w, int(np.ceil(cx + bw / 2.0)))
    iy2 = min(h, int(np.ceil(cy + bh / 2.0)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return ix1, iy1, ix2, iy2


def crop(image: ImageArray, box: tuple[int, int, int, int]) -> ImageArray:
    x1, y1, x2, y2 = box
    return np.ascontiguousarray(image[y1:y2, x1:x2])


def resize_crop(
    crop_bgr: ImageArray,
    size_hw: tuple[int, int],
    mode: ResizeMode = "letterbox",
    pad_value: tuple[int, int, int] = (104, 116, 124),
) -> ImageArray:
    """Resize a BGR crop to ``size_hw``.

    ``letterbox`` keeps the aspect ratio and pads (default pad = ImageNet mean in BGR, so
    padding is ~0 after normalisation); ``stretch`` resizes directly.
    """
    import cv2  # noqa: PLC0415

    th, tw = size_hw
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("cannot resize an empty crop")
    if mode == "stretch":
        interp = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_LINEAR
        return np.asarray(cv2.resize(crop_bgr, (tw, th), interpolation=interp), dtype=np.uint8)
    scale = min(th / h, tw / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=interp)
    canvas = np.empty((th, tw, 3), dtype=np.uint8)
    canvas[:] = np.asarray(pad_value, dtype=np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def to_batch(
    crops_bgr: Sequence[ImageArray],
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> npt.NDArray[np.float32]:
    """Stack equally sized BGR uint8 crops into an ``(N, 3, H, W)`` normalised RGB batch."""
    if not crops_bgr:
        raise ValueError("empty batch")
    bgr = np.stack(crops_bgr).astype(np.float32) / np.float32(255.0)  # N,H,W,3
    rgb = bgr[..., ::-1]
    mean_a = np.asarray(mean, dtype=np.float32)
    std_a = np.asarray(std, dtype=np.float32)
    normed = (rgb - mean_a) / std_a
    return np.ascontiguousarray(normed.transpose(0, 3, 1, 2), dtype=np.float32)


# --- Quality heuristics -----------------------------------------------------------------


def sharpness(crop_bgr: ImageArray) -> float:
    """Variance of a 4-neighbour Laplacian on the grey image (higher = sharper)."""
    gray = crop_bgr.astype(np.float32) @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )
    return float(lap.var())


def _ramp(value: float, low: float, high: float) -> float:
    """0 at or below ``low``, 1 at or above ``high``, linear in between."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def quality_score(
    crop_bgr: ImageArray,
    bbox_xyxy: FloatArray,
    image_hw: tuple[int, int],
    min_side_px: float,
    good_side_px: float,
    blur_ref: float,
    border_penalty: float = 0.2,
) -> float:
    """0..1 trust estimate from crop size, sharpness and truncation at the image border.

    * size: the short side of the detection box ramps from ``min_side_px`` (0) to
      ``good_side_px`` (1);
    * blur: Laplacian variance ramps from 0 to ``blur_ref``, floored at 0.1 so a soft but
      large crop is not discarded outright;
    * truncation: each box side touching the image border costs ``border_penalty``
      (the animal is probably cut off, fewer markings visible).
    """
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    short = min(x2 - x1, y2 - y1)
    size_q = _ramp(short, min_side_px, good_side_px)
    blur_q = max(0.1, _ramp(sharpness(crop_bgr), 0.0, blur_ref))
    h, w = image_hw
    touching = sum((x1 <= 1.0, y1 <= 1.0, x2 >= w - 1.0, y2 >= h - 1.0))
    trunc_q = max(0.0, 1.0 - border_penalty * touching)
    return float(np.clip(size_q * blur_q * trunc_q, 0.0, 1.0))
