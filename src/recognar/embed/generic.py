"""Generic object appearance embeddings (``Modality.GENERIC``). Owner: WP-E.

Works for any detector class without a dedicated re-identification model (carts, robots,
bags, suitcases, vehicles...). The embedder is split into three pluggable parts:

* **crop extraction** (:func:`extract_crop`): bbox crop with a little context, optional
  YOLO instance mask (background suppressed) and a local quality estimate from size, blur
  and truncation at the frame border;
* a **backbone** (:class:`GenericBackbone`) turning crops into raw feature vectors:

  - :class:`ColorHistogramBackbone` -- no weights, pure NumPy/OpenCV, weak but cheap;
  - ``TorchBackbone`` (DINOv2 ViT-S/14, CLIP, any ``nn.Module``) and ``OnnxBackbone`` in
    :mod:`recognar.embed._generic_neural` (imported lazily, needs ``recognar[generic]``);

* an optional **projection** (:class:`EmbeddingProjection`), e.g. class-conditioned
  :class:`PCAWhitening` fitted from gallery statistics.

The embedder L2-normalises the result and tags it with ``model_name``, which encodes the
backbone *and* the projection so embeddings from different spaces are never compared.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from recognar.core.types import Detection, Embedding, Frame, ImageArray, Modality

F32Array = npt.NDArray[np.float32]
MaskArray = npt.NDArray[np.bool_]

IMAGENET_MEAN_RGB: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB: tuple[float, float, float] = (0.229, 0.224, 0.225)
CLIP_MEAN_RGB: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD_RGB: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def settings_digest(settings: BaseModel, length: int = 8) -> str:
    """Short stable hash of a settings object (used to version ``model_name``)."""
    payload = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()[:length]


def _cv2() -> Any:
    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "opencv is required by the generic embedder: pip install 'recognar[generic]'"
        ) from exc
    return cv2


# --- Settings -------------------------------------------------------------------------


class GenericEmbedderSettings(_Strict):
    """Class selection, cropping and quality settings of :class:`GenericEmbedder`."""

    allow_classes: tuple[str, ...] | None = None
    """Classes to embed. None = every class (minus ``deny_classes``)."""

    deny_classes: tuple[str, ...] = ("person", "dog", "cat")
    """Classes never embedded here (they have dedicated embedders). Deny wins over allow."""

    use_mask: bool = True
    """Suppress background with ``Detection.mask`` when the detector provides one."""

    min_mask_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    """Masks covering less than this fraction of the bbox are considered broken and ignored."""

    context_pad: float = Field(default=0.0, ge=0.0, le=1.0)
    """Extra context around the bbox, as a fraction of its width / height per side."""

    min_crop_px: int = Field(default=16, gt=0)
    """Crops whose shorter side is below this (in frame pixels) yield ``None``."""

    good_crop_px: int = Field(default=96, gt=0)
    """Shorter side at which the size term of the quality saturates to 1."""

    blur_threshold: float = Field(default=60.0, gt=0.0)
    """Laplacian variance (on a 64x64 grey crop) at which the blur term saturates to 1."""

    edge_margin_px: float = Field(default=2.0, ge=0.0)
    """A bbox side closer than this to the frame border counts as truncated."""

    truncation_penalty: float = Field(default=0.6, ge=0.0, le=1.0)
    """Quality multiplier applied per truncated side (compounded, at most two sides)."""

    batch_size: int = Field(default=32, gt=0)
    """Maximum crops per backbone call."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.good_crop_px < self.min_crop_px:
            raise ValueError("good_crop_px must be >= min_crop_px")
        return self


# --- Crops and quality ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectCrop:
    """One detection cut out of a frame."""

    image: ImageArray
    """BGR ``uint8`` crop ``(h, w, 3)``; background is *not* altered here."""

    mask: MaskArray | None
    """Foreground mask aligned with ``image`` or None (whole crop is foreground)."""

    quality: float
    """0..1 from size, blur and truncation."""

    cls: str = ""


def _resize_mask_nearest(mask: MaskArray, height: int, width: int) -> MaskArray:
    """Nearest-neighbour resize of a boolean mask (e.g. model-resolution YOLO masks)."""
    mh, mw = mask.shape
    rows = np.minimum((np.arange(height) * mh) // height, mh - 1)
    cols = np.minimum((np.arange(width) * mw) // width, mw - 1)
    return np.asarray(mask[rows[:, None], cols[None, :]], dtype=np.bool_)


def laplacian_variance(gray: npt.NDArray[np.floating]) -> float:
    """Variance of the 4-neighbour Laplacian (a standard focus / blur measure)."""
    g = np.asarray(gray, dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def crop_quality(
    image: ImageArray,
    box_wh: tuple[float, float],
    truncated_sides: int,
    settings: GenericEmbedderSettings,
) -> float:
    """Quality in [0, 1] = size term x blur term x truncation term."""
    min_side = min(box_wh)
    size_q = float(np.clip(min_side / settings.good_crop_px, 0.0, 1.0))
    cv2 = _cv2()
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    blur_q = float(np.clip(laplacian_variance(gray) / settings.blur_threshold, 0.0, 1.0))
    trunc_q = settings.truncation_penalty ** min(truncated_sides, 2)
    return float(np.clip(size_q * blur_q * trunc_q, 0.0, 1.0))


def extract_crop(
    frame: Frame, det: Detection, settings: GenericEmbedderSettings
) -> ObjectCrop | None:
    """Cut ``det`` out of ``frame``; None if the visible crop is too small."""
    fh, fw = frame.height, frame.width
    x1, y1, x2, y2 = (float(v) for v in det.bbox_xyxy)
    bw, bh = x2 - x1, y2 - y1
    margin = settings.edge_margin_px
    truncated = sum(
        int(b) for b in (x1 <= margin, y1 <= margin, x2 >= fw - margin, y2 >= fh - margin)
    )
    px, py = bw * settings.context_pad, bh * settings.context_pad
    cx1 = int(np.floor(max(0.0, x1 - px)))
    cy1 = int(np.floor(max(0.0, y1 - py)))
    cx2 = int(np.ceil(min(float(fw), x2 + px)))
    cy2 = int(np.ceil(min(float(fh), y2 + py)))
    if min(cx2 - cx1, cy2 - cy1) < settings.min_crop_px:
        return None
    image = np.ascontiguousarray(frame.image[cy1:cy2, cx1:cx2])

    mask: MaskArray | None = None
    if settings.use_mask and det.mask is not None and det.mask.ndim == 2:
        full = det.mask.astype(np.bool_, copy=False)
        if full.shape != (fh, fw):
            full = _resize_mask_nearest(full, fh, fw)
        crop_mask = np.ascontiguousarray(full[cy1:cy2, cx1:cx2])
        box_area = max(1.0, bw * bh)
        if float(crop_mask.sum()) >= settings.min_mask_fraction * box_area:
            mask = crop_mask

    vis_wh = (float(min(x2, fw) - max(x1, 0.0)), float(min(y2, fh) - max(y1, 0.0)))
    quality = crop_quality(image, vis_wh, truncated, settings)
    return ObjectCrop(image=image, mask=mask, quality=quality, cls=det.cls)


def suppress_background(
    image: ImageArray, mask: MaskArray | None, fill_bgr: tuple[int, int, int]
) -> ImageArray:
    """Copy of ``image`` with pixels outside ``mask`` set to ``fill_bgr``."""
    if mask is None:
        return image
    out = image.copy()
    out[~mask] = np.asarray(fill_bgr, dtype=np.uint8)
    return out


def letterbox(
    image: ImageArray, size_hw: tuple[int, int], fill_bgr: tuple[int, int, int]
) -> ImageArray:
    """Resize keeping aspect ratio and pad (centred) to ``size_hw`` with ``fill_bgr``."""
    cv2 = _cv2()
    th, tw = size_hw
    h, w = image.shape[:2]
    scale = min(th / h, tw / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    out = np.empty((th, tw, 3), dtype=np.uint8)
    out[:] = np.asarray(fill_bgr, dtype=np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    out[top : top + nh, left : left + nw] = resized
    return out


# --- Neural preprocessing / pooling shared by the torch and ONNX backends --------------

Pooling = Literal["cls", "mean", "gem", "cls_gem"]


class NeuralSettings(_Strict):
    """Input preprocessing and output pooling of a neural backbone."""

    input_size: tuple[int, int] = (224, 224)
    """Network input ``(height, width)``; ViT-S/14 needs multiples of 14."""

    mean_rgb: tuple[float, float, float] = IMAGENET_MEAN_RGB
    std_rgb: tuple[float, float, float] = IMAGENET_STD_RGB
    pooling: Pooling = "cls"
    """How token outputs ``(B, T, D)`` are pooled. Ignored for ``(B, D)`` outputs.
    ``cls``: first token; ``mean`` / ``gem``: over patch tokens (after
    ``num_prefix_tokens``); ``cls_gem``: L2-normalised CLS and GeM concatenated."""

    gem_p: float = Field(default=3.0, ge=1.0)
    num_prefix_tokens: int = Field(default=1, ge=0)
    """CLS + register tokens in front of the patch tokens (DINOv2: 1, with registers: 5)."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.pooling in ("cls", "cls_gem") and self.num_prefix_tokens < 1:
            raise ValueError(f"pooling={self.pooling!r} needs num_prefix_tokens >= 1")
        return self

    @property
    def fill_bgr(self) -> tuple[int, int, int]:
        """Mean colour (normalises to ~0) used for padding and suppressed background."""
        r, g, b = (round(255.0 * m) for m in self.mean_rgb)
        return (b, g, r)


DINOV2_SETTINGS = NeuralSettings()
"""DINOv2 ViT-S/14 at 224x224 with ImageNet normalisation and CLS pooling."""

CLIP_SETTINGS = NeuralSettings(mean_rgb=CLIP_MEAN_RGB, std_rgb=CLIP_STD_RGB)
"""CLIP image encoders (global ``encode_image`` output, so pooling is not used)."""


def preprocess_batch(crops: Sequence[ObjectCrop], settings: NeuralSettings) -> F32Array:
    """Crops -> normalised ``(N, 3, H, W)`` float32 RGB batch (mask, letterbox, scale)."""
    th, tw = settings.input_size
    batch = np.empty((len(crops), 3, th, tw), dtype=np.float32)
    mean = np.asarray(settings.mean_rgb, dtype=np.float32)[:, None, None]
    std = np.asarray(settings.std_rgb, dtype=np.float32)[:, None, None]
    fill = settings.fill_bgr
    for i, crop in enumerate(crops):
        img = letterbox(suppress_background(crop.image, crop.mask, fill), (th, tw), fill)
        rgb = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        batch[i] = (rgb - mean) / std
    return batch


def _l2n(x: F32Array) -> F32Array:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.asarray(x / np.maximum(norm, 1e-12), dtype=np.float32)


def pool_features(features: npt.NDArray[Any], settings: NeuralSettings) -> F32Array:
    """Backbone output -> ``(N, D)`` global descriptors.

    Accepts ``(N, D)`` (already global), ``(N, T, D)`` tokens or ``(N, C, H, W)`` CNN
    feature maps (treated as ``H*W`` patch tokens without prefix tokens).
    """
    f = np.asarray(features, dtype=np.float32)
    if f.ndim == 2:
        return f
    prefix = settings.num_prefix_tokens
    if f.ndim == 4:
        f = f.reshape(f.shape[0], f.shape[1], -1).transpose(0, 2, 1)
        prefix = 0
    if f.ndim != 3:
        raise ValueError(f"unsupported backbone output shape {f.shape}")
    if settings.pooling in ("cls", "cls_gem") and prefix < 1:
        raise ValueError("cls pooling needs a CLS token")
    patches = f[:, prefix:, :]
    if settings.pooling == "cls":
        return np.ascontiguousarray(f[:, 0, :])
    if patches.shape[1] == 0:
        raise ValueError("no patch tokens to pool")
    if settings.pooling == "mean":
        return np.asarray(patches.mean(axis=1), dtype=np.float32)
    p = settings.gem_p
    gem = np.asarray(
        np.power(np.power(np.clip(patches, 1e-6, None), p).mean(axis=1), 1.0 / p),
        dtype=np.float32,
    )
    if settings.pooling == "gem":
        return gem
    return np.concatenate([_l2n(np.ascontiguousarray(f[:, 0, :])), _l2n(gem)], axis=1)


# --- Backbones ------------------------------------------------------------------------


@runtime_checkable
class GenericBackbone(Protocol):
    """Turns object crops into raw (not necessarily normalised) feature vectors."""

    @property
    def name(self) -> str:
        """Identifier with version; becomes (part of) ``Embedding.model``."""
        ...

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        """``(len(crops), D)`` float32 features, one row per crop."""
        ...


class ColorHistogramSettings(_Strict):
    """Settings of the weight-free :class:`ColorHistogramBackbone`."""

    work_size: int = Field(default=64, ge=8)
    """Crops are resized to ``work_size x work_size`` first (scale invariance, speed)."""

    hue_bins: int = Field(default=12, ge=2)
    sat_bins: int = Field(default=3, ge=1)
    gray_bins: int = Field(default=4, ge=1)
    """Value bins for achromatic pixels (low saturation or very dark)."""

    min_saturation: int = Field(default=40, ge=0, le=255)
    min_value: int = Field(default=40, ge=0, le=255)
    orient_bins: int = Field(default=8, ge=0)
    """Unsigned gradient-orientation bins (pattern / texture); 0 disables texture."""

    pyramid: tuple[int, ...] = (1, 2)
    """Spatial pyramid levels: level ``n`` splits the crop into an ``n x n`` grid."""

    color_weight: float = Field(default=1.0, ge=0.0)
    texture_weight: float = Field(default=0.6, ge=0.0)


class ColorHistogramBackbone:
    """Weight-free descriptor: HSV colour + gradient-orientation histograms on a spatial
    pyramid, Hellinger-mapped (square root) so cosine similarity equals the Bhattacharyya
    coefficient between histograms.

    Much weaker than a neural backbone (no viewpoint / illumination invariance, confuses
    objects of similar colour); meant for very low-power robots and for tests.
    """

    VERSION = 1

    def __init__(self, settings: ColorHistogramSettings | None = None) -> None:
        self._s = settings or ColorHistogramSettings()
        default = self._s == ColorHistogramSettings()
        suffix = "" if default else f"-{settings_digest(self._s)}"
        self._name = f"hsvhist@{self.VERSION}{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        s = self._s
        per_cell = s.hue_bins * s.sat_bins + s.gray_bins + s.orient_bins
        return per_cell * sum(n * n for n in s.pyramid)

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        for i, crop in enumerate(crops):
            out[i] = self._describe(crop)
        return out

    def _describe(self, crop: ObjectCrop) -> F32Array:
        s = self._s
        cv2 = _cv2()
        ws = s.work_size
        img = cv2.resize(crop.image, (ws, ws), interpolation=cv2.INTER_AREA)
        fg = (
            np.ones((ws, ws), dtype=np.bool_)
            if crop.mask is None
            else _resize_mask_nearest(crop.mask, ws, ws)
        )
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue, sat, val = hsv[..., 0] / 180.0, hsv[..., 1], hsv[..., 2]

        n_chroma = s.hue_bins * s.sat_bins
        n_color = n_chroma + s.gray_bins
        chroma = (sat >= s.min_saturation) & (val >= s.min_value)
        # Soft (linear) hue binning, circular, so small hue shifts move mass smoothly.
        hpos = hue * s.hue_bins - 0.5
        h0 = np.floor(hpos)
        frac = hpos - h0
        h0i = h0.astype(np.int64) % s.hue_bins
        h1i = (h0i + 1) % s.hue_bins
        sbin = np.minimum((sat / 256.0 * s.sat_bins).astype(np.int64), s.sat_bins - 1)
        gbin = n_chroma + np.minimum((val / 256.0 * s.gray_bins).astype(np.int64), s.gray_bins - 1)
        idx_a = np.where(chroma, h0i * s.sat_bins + sbin, gbin)
        idx_b = np.where(chroma, h1i * s.sat_bins + sbin, gbin)
        w_a = np.where(chroma, 1.0 - frac, 0.5).astype(np.float32)
        w_b = np.where(chroma, frac, 0.5).astype(np.float32)

        # Erode the mask by one pixel: resized border pixels blend object and background,
        # and gradients across the border describe the silhouette rather than the object.
        inner = fg.copy()
        inner[1:-1, 1:-1] &= fg[:-2, 1:-1] & fg[2:, 1:-1] & fg[1:-1, :-2] & fg[1:-1, 2:]
        color_fg = inner if crop.mask is not None and inner.any() else fg

        if s.orient_bins:
            # Colour gradients (strongest channel per pixel, as in colour HOG) so edges
            # between equally bright colours still count.
            chans = img.astype(np.float32)
            gx = np.zeros_like(chans)
            gy = np.zeros_like(chans)
            gx[:, 1:-1] = chans[:, 2:] - chans[:, :-2]
            gy[1:-1, :] = chans[2:, :] - chans[:-2, :]
            mags = np.hypot(gx, gy)
            best = np.argmax(mags, axis=2)[..., None]
            gx = np.take_along_axis(gx, best, axis=2)[..., 0]
            gy = np.take_along_axis(gy, best, axis=2)[..., 0]
            mag = np.where(inner, np.take_along_axis(mags, best, axis=2)[..., 0], 0.0)
            ang = np.mod(np.arctan2(gy, gx), np.pi)
            obin = np.minimum((ang / np.pi * s.orient_bins).astype(np.int64), s.orient_bins - 1)

        blocks: list[F32Array] = []
        for level in s.pyramid:
            cell_w = 1.0 / level  # each level contributes unit squared norm per block type
            edges = np.linspace(0, ws, level + 1).astype(int)
            for r in range(level):
                for c in range(level):
                    sl = (slice(edges[r], edges[r + 1]), slice(edges[c], edges[c + 1]))
                    m = color_fg[sl]
                    color = np.bincount(idx_a[sl][m], w_a[sl][m], minlength=n_color)
                    color += np.bincount(idx_b[sl][m], w_b[sl][m], minlength=n_color)
                    blocks.append(_hellinger(color) * (s.color_weight * cell_w))
                    if s.orient_bins:
                        tex = np.bincount(obin[sl].ravel(), mag[sl].ravel(), s.orient_bins)
                        blocks.append(_hellinger(tex) * (s.texture_weight * cell_w))
        return np.concatenate(blocks).astype(np.float32)


def _hellinger(hist: npt.NDArray[np.floating]) -> F32Array:
    total = float(hist.sum())
    if total <= 0.0:
        return np.zeros(hist.shape, dtype=np.float32)
    return np.sqrt(hist / total).astype(np.float32)


# --- Projections (whitening hook) -----------------------------------------------------


@runtime_checkable
class EmbeddingProjection(Protocol):
    """Post-backbone linear/non-linear map, possibly conditioned on the detector class.

    Its ``name`` must change whenever the mapping changes (e.g. refit), because it is part
    of ``Embedding.model`` and embeddings from different projections are not comparable.
    """

    @property
    def name(self) -> str: ...

    def apply(self, features: F32Array, classes: Sequence[str]) -> F32Array:
        """``(N, D) -> (N, D')``; ``classes[i]`` is the detector class of row ``i``."""
        ...


_GLOBAL_KEY = ""


@dataclass(frozen=True, slots=True)
class _WhiteningStats:
    mean: F32Array
    """``(D,)``."""

    matrix: F32Array
    """``(D, K)``: ``y = (x - mean) @ matrix``."""


class PCAWhitening:
    """PCA whitening fitted from gallery embeddings, optionally one transform per class.

    Classes with too few samples use the global transform. Whitening down-weights the
    directions every object of a class shares (e.g. "suitcase-ness"), which helps telling
    two instances of the same class apart. The output dimension is the same for all
    classes, so the gallery stays a single vector space per ``model_name``.
    """

    def __init__(self, stats: dict[str, _WhiteningStats]) -> None:
        if _GLOBAL_KEY not in stats:
            raise ValueError("PCAWhitening needs a global transform")
        dims = {(st.matrix.shape[0], st.matrix.shape[1]) for st in stats.values()}
        if len(dims) != 1:
            raise ValueError(f"inconsistent transform shapes {dims}")
        self._stats = stats
        h = hashlib.sha1(usedforsecurity=False)
        for key in sorted(stats):
            h.update(key.encode("utf-8"))
            h.update(np.ascontiguousarray(stats[key].mean).tobytes())
            h.update(np.ascontiguousarray(stats[key].matrix).tobytes())
        self._name = f"pcaw{self.out_dim}-{h.hexdigest()[:8]}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def in_dim(self) -> int:
        return int(self._stats[_GLOBAL_KEY].matrix.shape[0])

    @property
    def out_dim(self) -> int:
        return int(self._stats[_GLOBAL_KEY].matrix.shape[1])

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted(k for k in self._stats if k != _GLOBAL_KEY))

    @staticmethod
    def _fit_one(x: F32Array, out_dim: int, shrinkage: float) -> _WhiteningStats:
        x64 = np.asarray(x, dtype=np.float64)
        mean = x64.mean(axis=0)
        centred = x64 - mean
        cov = centred.T @ centred / max(1, len(x64) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:out_dim]
        evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
        reg = shrinkage * float(np.mean(np.clip(np.linalg.eigvalsh(cov), 0.0, None))) + 1e-8
        matrix = evecs / np.sqrt(evals + reg)
        return _WhiteningStats(mean.astype(np.float32), matrix.astype(np.float32))

    @classmethod
    def fit(
        cls,
        features: npt.ArrayLike,
        classes: Sequence[str] | None = None,
        out_dim: int | None = None,
        shrinkage: float = 0.1,
        min_class_samples: int = 32,
    ) -> PCAWhitening:
        """Fit from ``(N, D)`` features (raw backbone outputs or normalised embeddings).

        Args:
            classes: class of each row; enables per-class transforms.
            out_dim: kept principal components (default ``min(D, N - 1)``).
            shrinkage: eigenvalue regulariser as a fraction of the mean eigenvalue; avoids
                blowing up noise directions when samples are few.
            min_class_samples: classes with fewer rows fall back to the global transform.
        """
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or len(x) < 2:
            raise ValueError("need a (N, D) array with N >= 2")
        k = min(x.shape[1], len(x) - 1) if out_dim is None else out_dim
        if not 1 <= k <= x.shape[1]:
            raise ValueError(f"out_dim must be in [1, {x.shape[1]}], got {k}")
        stats = {_GLOBAL_KEY: cls._fit_one(x, k, shrinkage)}
        if classes is not None:
            if len(classes) != len(x):
                raise ValueError("classes must have one entry per row")
            labels = np.asarray(classes, dtype=object)
            for name in sorted(set(classes)):
                rows = x[labels == name]
                if len(rows) >= max(min_class_samples, 2):
                    stats[name] = cls._fit_one(rows, k, shrinkage)
        return cls(stats)

    def apply(self, features: F32Array, classes: Sequence[str]) -> F32Array:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"expected (N, {self.in_dim}) features, got {x.shape}")
        out = np.empty((len(x), self.out_dim), dtype=np.float32)
        for i, row in enumerate(x):
            st = self._stats.get(classes[i] if i < len(classes) else _GLOBAL_KEY)
            st = st or self._stats[_GLOBAL_KEY]
            out[i] = (row - st.mean) @ st.matrix
        return out

    def save(self, path: str | Path) -> None:
        """Store as ``.npz`` (no pickle)."""
        arrays: dict[str, F32Array] = {}
        for i, key in enumerate(sorted(self._stats)):
            arrays[f"mean_{i}"] = self._stats[key].mean
            arrays[f"matrix_{i}"] = self._stats[key].matrix
        keys = np.asarray(sorted(self._stats), dtype=np.str_)
        np.savez(Path(path), keys=keys, **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path) -> PCAWhitening:
        with np.load(Path(path), allow_pickle=False) as data:
            keys = [str(k) for k in data["keys"]]
            stats = {
                key: _WhiteningStats(
                    np.asarray(data[f"mean_{i}"], dtype=np.float32),
                    np.asarray(data[f"matrix_{i}"], dtype=np.float32),
                )
                for i, key in enumerate(keys)
            }
        return cls(stats)


# --- Embedder -------------------------------------------------------------------------


class GenericEmbedder:
    """``Embedder`` for any object class (``Modality.GENERIC``).

    Args:
        backbone: feature extractor; default is the weight-free
            :class:`ColorHistogramBackbone`. For production use a DINOv2 backbone from
            :mod:`recognar.embed._generic_neural` (``load_dinov2_torch`` / ``OnnxBackbone``).
        settings: class selection, cropping and quality settings.
        projection: optional post-backbone projection (e.g. :class:`PCAWhitening`).
    """

    def __init__(
        self,
        backbone: GenericBackbone | None = None,
        settings: GenericEmbedderSettings | None = None,
        projection: EmbeddingProjection | None = None,
    ) -> None:
        self._backbone: GenericBackbone = backbone or ColorHistogramBackbone()
        self._settings = settings or GenericEmbedderSettings()
        self._projection = projection
        self._allow = (
            None
            if self._settings.allow_classes is None
            else frozenset(self._settings.allow_classes)
        )
        self._deny = frozenset(self._settings.deny_classes)

    @property
    def modality(self) -> Modality:
        return Modality.GENERIC

    @property
    def model_name(self) -> str:
        if self._projection is None:
            return self._backbone.name
        return f"{self._backbone.name}+{self._projection.name}"

    @property
    def settings(self) -> GenericEmbedderSettings:
        return self._settings

    @property
    def backbone(self) -> GenericBackbone:
        return self._backbone

    def supports(self, cls: str) -> bool:
        if cls in self._deny:
            return False
        return self._allow is None or cls in self._allow

    def extract_features(
        self, frame: Frame, detections: Sequence[Detection]
    ) -> tuple[list[int], F32Array]:
        """Raw backbone features (before projection / normalisation) of the usable
        detections, with their indices. Use it to collect statistics for
        :meth:`PCAWhitening.fit`."""
        crops, idx = self._crops(frame, detections)
        return idx, self._run_backbone(crops)

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out: list[Embedding | None] = [None] * len(detections)
        crops, idx = self._crops(frame, detections)
        if not crops:
            return out
        feats = self._run_backbone(crops)
        if self._projection is not None:
            feats = self._projection.apply(feats, [c.cls for c in crops])
        name = self.model_name
        for row, i, crop in zip(feats, idx, crops, strict=True):
            norm = float(np.linalg.norm(row))
            if norm == 0.0 or not np.isfinite(norm):
                continue
            out[i] = Embedding.from_raw(row, name, Modality.GENERIC, quality=crop.quality)
        return out

    def _crops(
        self, frame: Frame, detections: Sequence[Detection]
    ) -> tuple[list[ObjectCrop], list[int]]:
        crops: list[ObjectCrop] = []
        idx: list[int] = []
        for i, det in enumerate(detections):
            if not self.supports(det.cls):
                continue
            crop = extract_crop(frame, det, self._settings)
            if crop is not None:
                crops.append(crop)
                idx.append(i)
        return crops, idx

    def _run_backbone(self, crops: Sequence[ObjectCrop]) -> F32Array:
        bs = self._settings.batch_size
        parts = [self._backbone.extract(crops[i : i + bs]) for i in range(0, len(crops), bs)]
        if not parts:
            return np.zeros((0, 0), dtype=np.float32)
        feats = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        if feats.shape[0] != len(crops):
            raise RuntimeError(f"backbone returned {feats.shape[0]} rows for {len(crops)} crops")
        return feats


__all__ = [
    "CLIP_SETTINGS",
    "DINOV2_SETTINGS",
    "ColorHistogramBackbone",
    "ColorHistogramSettings",
    "EmbeddingProjection",
    "GenericBackbone",
    "GenericEmbedder",
    "GenericEmbedderSettings",
    "NeuralSettings",
    "ObjectCrop",
    "PCAWhitening",
    "crop_quality",
    "extract_crop",
    "letterbox",
    "pool_features",
    "preprocess_batch",
    "suppress_background",
]
