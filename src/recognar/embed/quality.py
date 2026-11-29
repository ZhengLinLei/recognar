"""Sample-quality scoring (0..1) for person face and body crops.

Every component score is in ``[0, 1]`` with 1 = ideal; the overall quality is their
geometric mean, so any single hard failure (score 0) zeroes the result while several mild
issues degrade it gently. Gallery code uses ``Embedding.quality`` to decide whether a sample
may become a prototype (``GalleryConfig.min_quality``, default 0.5), and embedders drop
samples below their own ``min_quality`` (see ``docs/modules/person.md``).

Pure numpy: no OpenCV needed.

Default thresholds (heuristics; tune on deployment data):

=====================  =================================  ===========================
Component              Score 0 at / below                 Score 1 at / above
=====================  =================================  ===========================
face size (min side)   24 px                              80 px
face blur (lap. var.)  10 (on the 112x112 aligned crop)   100
face yaw ratio         0.6 (nose offset / eye distance)   0
face pitch deviation   0.35 (from frontal ratio 0.49)     0
body height            48 px                              160 px
body blur (lap. var.)  5 (on the 128x64 resized crop)     60
body aspect (h / w)    log-Gaussian around 2.5, sigma 0.45 (h/w 1.25 -> 0.31)
body truncation        x0.7 per touched top/bottom edge, x0.8 per touched left/right edge
=====================  =================================  ===========================
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from recognar.core.types import FloatArray, ImageArray
from recognar.embed._crops import ARCFACE_TEMPLATE_112


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FaceQualitySettings(_Settings):
    min_size_px: float = Field(default=24.0, gt=0)
    """Face bbox short side at or below which the size score is 0."""

    good_size_px: float = Field(default=80.0, gt=0)
    """Face bbox short side at or above which the size score is 1."""

    blur_low: float = Field(default=10.0, ge=0)
    """Laplacian variance of the aligned 112x112 crop at or below which blur score is 0."""

    blur_high: float = Field(default=100.0, gt=0)
    max_yaw_ratio: float = Field(default=0.6, gt=0)
    """Horizontal nose offset from the eye midpoint, divided by the inter-ocular
    distance, at which the yaw score reaches 0 (~ beyond 50-60 deg of yaw)."""

    max_pitch_dev: float = Field(default=0.35, gt=0)
    """Deviation of the eye-nose / eye-mouth ratio from frontal at which pitch score is 0."""

    use_detector_score: bool = True
    """Include the face detector confidence as a quality component."""

    @model_validator(mode="after")
    def _ordered(self) -> FaceQualitySettings:
        if self.good_size_px <= self.min_size_px:
            raise ValueError("good_size_px must be > min_size_px")
        if self.blur_high <= self.blur_low:
            raise ValueError("blur_high must be > blur_low")
        return self


class BodyQualitySettings(_Settings):
    min_height_px: float = Field(default=48.0, gt=0)
    good_height_px: float = Field(default=160.0, gt=0)
    blur_low: float = Field(default=5.0, ge=0)
    """Laplacian variance of the crop resized to 128x64 at or below which blur score is 0."""

    blur_high: float = Field(default=60.0, gt=0)
    expected_aspect: float = Field(default=2.5, gt=0)
    """Typical height / width of a standing, fully visible person."""

    aspect_sigma: float = Field(default=0.45, gt=0)
    """Std-dev of the log aspect ratio around ``expected_aspect``."""

    border_margin_px: float = Field(default=2.0, ge=0)
    """A bbox edge within this distance of the image border counts as truncated."""

    vertical_edge_penalty: float = Field(default=0.7, ge=0, le=1)
    """Multiplier per truncated top / bottom edge (head or feet cut off)."""

    horizontal_edge_penalty: float = Field(default=0.8, ge=0, le=1)
    """Multiplier per truncated left / right edge."""

    @model_validator(mode="after")
    def _ordered(self) -> BodyQualitySettings:
        if self.good_height_px <= self.min_height_px:
            raise ValueError("good_height_px must be > min_height_px")
        if self.blur_high <= self.blur_low:
            raise ValueError("blur_high must be > blur_low")
        return self


# --- primitives -----------------------------------------------------------------------


def ramp(value: float, low: float, high: float) -> float:
    """0 at or below ``low``, 1 at or above ``high``, smoothstep in between."""
    if high <= low:
        raise ValueError("high must be > low")
    t = min(1.0, max(0.0, (value - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def combine(scores: Iterable[float]) -> float:
    """Geometric mean of component scores in ``[0, 1]``; 0 if any component is 0."""
    vals = [min(1.0, max(0.0, float(s))) for s in scores]
    if not vals:
        return 0.0
    if min(vals) <= 0.0:
        return 0.0
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))


def to_gray(image: ImageArray) -> FloatArray:
    """BGR ``uint8`` (or already single-channel) image -> float64 luminance."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299


def laplacian_variance(image: ImageArray | FloatArray) -> float:
    """Variance of the 4-neighbour Laplacian (same as ``cv2.Laplacian(ksize=1)``).

    The classic focus measure: low values = blurry / flat crop.
    """
    g = to_gray(np.asarray(image))
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def size_score(size_px: float, min_px: float, good_px: float) -> float:
    return ramp(size_px, min_px, good_px)


def blur_score(lap_var: float, low: float, high: float) -> float:
    return ramp(lap_var, low, high)


def aspect_score(width: float, height: float, expected: float, sigma: float) -> float:
    """Log-Gaussian score of ``height / width`` around ``expected``."""
    if width <= 0 or height <= 0:
        return 0.0
    z = math.log((height / width) / expected) / sigma
    return float(math.exp(-0.5 * z * z))


def truncation_score(
    bbox: FloatArray,
    image_width: int,
    image_height: int,
    margin_px: float = 2.0,
    vertical_penalty: float = 0.7,
    horizontal_penalty: float = 0.8,
) -> float:
    """Penalise boxes cut by the image border (the object continues outside the view)."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    score = 1.0
    if y1 <= margin_px:
        score *= vertical_penalty
    if y2 >= image_height - margin_px:
        score *= vertical_penalty
    if x1 <= margin_px:
        score *= horizontal_penalty
    if x2 >= image_width - margin_px:
        score *= horizontal_penalty
    return score


def _raw_pose_ratios(landmarks: FloatArray) -> tuple[float, float]:
    """(yaw, eye-nose / eye-mouth ratio) after removing roll; see ``face_pose_ratios``."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    le, re = lm[0], lm[1]
    eye_vec = re - le
    iod = float(np.hypot(*eye_vec))
    if iod <= 1e-6:
        return math.inf, math.inf
    c, s = eye_vec / iod
    R = np.array([[c, s], [-s, c]])  # rotates the eye vector onto +x
    p = (lm - (le + re) / 2.0) @ R.T
    mouth_y = float((p[3, 1] + p[4, 1]) / 2.0)
    yaw = float(p[2, 0] / iod)
    if mouth_y <= 1e-6:
        return yaw, math.inf
    return yaw, float(p[2, 1] / mouth_y)


FRONTAL_PITCH_RATIO = _raw_pose_ratios(ARCFACE_TEMPLATE_112)[1]
"""Eye-nose / eye-mouth vertical ratio of the ArcFace template (~0.495): a frontal face."""


def face_pose_ratios(landmarks: FloatArray) -> tuple[float, float]:
    """Yaw and pitch proxies from 5 face landmarks (eyes, nose, mouth corners).

    Roll is removed first (rotate so the eye line is horizontal). Then:

    * ``yaw``: horizontal offset of the nose from the eye midpoint, divided by the
      inter-ocular distance (0 = frontal, sign = direction).
    * ``pitch``: ``(nose_y - eye_y) / (mouth_y - eye_y)`` minus the frontal value
      (``FRONTAL_PITCH_RATIO`` ~ 0.49); positive = looking down.
    """
    yaw, ratio = _raw_pose_ratios(landmarks)
    return yaw, ratio - FRONTAL_PITCH_RATIO


def frontal_score(
    landmarks: FloatArray, max_yaw_ratio: float = 0.6, max_pitch: float = 0.35
) -> float:
    """1 for a frontal face, falling quadratically to 0 at the yaw / pitch limits."""
    yaw, pitch = face_pose_ratios(landmarks)
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        return 0.0
    yaw_s = max(0.0, 1.0 - (yaw / max_yaw_ratio) ** 2)
    pitch_s = max(0.0, 1.0 - (pitch / max_pitch) ** 2)
    return yaw_s * pitch_s


# --- composite scores -----------------------------------------------------------------


def face_quality(
    aligned: ImageArray,
    face_size_px: float,
    landmarks: FloatArray,
    detector_score: float = 1.0,
    settings: FaceQualitySettings | None = None,
) -> float:
    """Overall quality of a face sample.

    Args:
        aligned: the aligned 112x112 BGR crop fed to the recogniser (blur is measured on
            it so the value is independent of the original resolution).
        face_size_px: short side of the detected face box in the original frame.
        landmarks: ``(5, 2)`` landmarks in any consistent coordinate frame.
        detector_score: face detector confidence in ``[0, 1]``.
    """
    s = settings or FaceQualitySettings()
    parts = [
        size_score(face_size_px, s.min_size_px, s.good_size_px),
        blur_score(laplacian_variance(aligned), s.blur_low, s.blur_high),
        frontal_score(landmarks, s.max_yaw_ratio, s.max_pitch_dev),
    ]
    if s.use_detector_score:
        parts.append(detector_score)
    return combine(parts)


BODY_BLUR_SIZE = (64, 128)  # (width, height) the crop is resampled to before blur scoring


def _resample_nearest(gray: FloatArray, width: int, height: int) -> FloatArray:
    h, w = gray.shape
    ys = np.minimum((np.arange(height) + 0.5) * h / height, h - 1).astype(int)
    xs = np.minimum((np.arange(width) + 0.5) * w / width, w - 1).astype(int)
    out: FloatArray = gray[ys][:, xs]
    return out


def body_quality(
    image: ImageArray,
    bbox: FloatArray,
    settings: BodyQualitySettings | None = None,
) -> float:
    """Overall quality of a person body crop.

    Components: bbox height, blur of the crop (resampled to 128x64 so the threshold does
    not depend on distance), aspect ratio (sitting / occluded / partial people score
    lower) and truncation at the image border.
    """
    s = settings or BodyQualitySettings()
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = x2 - x1, y2 - y1
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w_img, math.ceil(x2)), min(h_img, math.ceil(y2))
    if bw <= 0 or bh <= 0 or ix2 - ix1 < 3 or iy2 - iy1 < 3:
        return 0.0
    gray = _resample_nearest(to_gray(image[iy1:iy2, ix1:ix2]), *BODY_BLUR_SIZE)
    parts = [
        size_score(bh, s.min_height_px, s.good_height_px),
        blur_score(laplacian_variance(gray), s.blur_low, s.blur_high),
        aspect_score(bw, bh, s.expected_aspect, s.aspect_sigma),
        truncation_score(
            np.asarray(bbox),
            w_img,
            h_img,
            s.border_margin_px,
            s.vertical_edge_penalty,
            s.horizontal_edge_penalty,
        ),
    ]
    return combine(parts)
