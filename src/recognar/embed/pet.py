"""Pet re-identification embedders (WP-D): whole-body (``PET_BODY``) and face (``PET_FACE``).

Use case: find a specific dog ("Jack") among many dogs of the same breed. Identity has to
come from fine individual cues (coat pattern, markings, face), so the embedders:

* crop each detection with some context margin and letterbox it (no aspect distortion,
  coat proportions are preserved),
* run a pluggable feature backend in batches (ONNX Runtime or PyTorch/timm, see
  ``_pet_backends``), optionally with horizontal-flip test-time augmentation,
* optionally apply a learnt linear projection (see ``eval/pet/finetune.py``),
* return L2-normalised ``float32`` :class:`Embedding` s with a 0..1 quality score, or None
  when the crop is unusable.

Backbone choice is documented in ``docs/modules/pet.md`` (default: DINOv2 ViT-S/14,
Apache-2.0). Weights are always local paths: nothing is downloaded.

``PetFaceEmbedder`` needs a face region; it gets one from a pluggable
:class:`FaceRegionProvider` (e.g. a dog-pose keypoint model or a dedicated pet-face
detector). Without a provider it returns None for every detection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from recognar.core.types import Detection, Embedding, FloatArray, Frame, ImageArray, Modality
from recognar.embed._pet_backends import FeatureBackend, OnnxBackend, TorchBackend
from recognar.embed._pet_preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizeMode,
    crop,
    expand_box,
    quality_score,
    resize_crop,
    to_batch,
)

__all__ = [
    "COCO_ANIMAL_CLASSES",
    "FaceRegion",
    "FaceRegionProvider",
    "KeypointFaceRegionProvider",
    "PetBodyEmbedder",
    "PetBodySettings",
    "PetFaceEmbedder",
    "PetFaceSettings",
    "load_projection",
]

COCO_ANIMAL_CLASSES: frozenset[str] = frozenset(
    {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)
"""COCO classes an animal re-ID embedder may be configured for."""

_Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
_Rgb = tuple[float, float, float]


class _PetSettingsBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    """Identifier copied into ``Embedding.model``; must change whenever weights, input size
    or projection change (e.g. ``"dinov2_vits14@224-lb-1"``)."""

    classes: frozenset[str] = frozenset({"dog", "cat"})
    """Detector classes this embedder handles (subset of ``COCO_ANIMAL_CLASSES``)."""

    input_size: tuple[int, int] = (224, 224)
    """Network input ``(H, W)``. Multiples of 14 for DINOv2, of 32 for Swin/CNNs."""

    resize_mode: ResizeMode = "letterbox"
    context_margin: Annotated[float, Field(ge=0.0, le=1.0)] = 0.1
    """Box growth per side, as a fraction of the box size (context helps ViTs)."""

    square_crop: bool = False
    """Grow the crop to a square before resizing (more background, less padding)."""

    mean: _Rgb = IMAGENET_MEAN
    std: _Rgb = IMAGENET_STD
    batch_size: Annotated[int, Field(gt=0)] = 16
    flip_tta: bool = False
    """Average the features of the crop and its horizontal mirror (2x cost)."""

    min_side_px: Annotated[float, Field(gt=0.0)] = 32.0
    """Detections whose short side is below this are skipped (None)."""

    good_side_px: Annotated[float, Field(gt=0.0)] = 128.0
    """Short side at which the size component of the quality reaches 1."""

    blur_ref: Annotated[float, Field(gt=0.0)] = 100.0
    """Laplacian variance at which the blur component of the quality reaches 1."""

    min_quality: _Fraction = 0.0
    """Embeddings with a lower quality are returned as None."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        unknown = self.classes - COCO_ANIMAL_CLASSES
        if unknown:
            raise ValueError(f"not COCO animal classes: {sorted(unknown)}")
        if not self.classes:
            raise ValueError("classes must not be empty")
        if min(self.input_size) <= 0:
            raise ValueError("input_size must be positive")
        if any(s <= 0 for s in self.std):
            raise ValueError("std must be positive")
        if self.good_side_px < self.min_side_px:
            raise ValueError("good_side_px must be >= min_side_px")
        return self


class PetBodySettings(_PetSettingsBase):
    """Settings of :class:`PetBodyEmbedder`."""


class PetFaceSettings(_PetSettingsBase):
    """Settings of :class:`PetFaceEmbedder` (face crops are smaller and tighter)."""

    context_margin: Annotated[float, Field(ge=0.0, le=1.0)] = 0.15
    square_crop: bool = True
    min_side_px: Annotated[float, Field(gt=0.0)] = 20.0
    good_side_px: Annotated[float, Field(gt=0.0)] = 80.0
    min_region_confidence: _Fraction = 0.3
    """Face regions with a lower provider confidence are ignored."""


# --- Shared machinery -------------------------------------------------------------------


def load_projection(path: str | Path) -> npt.NDArray[np.float32]:
    """Load a ``(D_in, D_out)`` projection matrix saved by ``eval/pet/finetune.py``."""
    arr = np.load(Path(path))
    if arr.ndim != 2:
        raise ValueError(f"projection must be 2-D, got shape {arr.shape}")
    return np.asarray(arr, dtype=np.float32)


class _CropEncoder:
    """Turns region boxes into normalised feature vectors using a backend."""

    def __init__(
        self,
        backend: FeatureBackend,
        settings: _PetSettingsBase,
        projection: npt.NDArray[np.float32] | None,
    ) -> None:
        self.backend = backend
        self.settings = settings
        self.projection = projection

    def prepare(self, image: ImageArray, box: FloatArray) -> tuple[ImageArray, ImageArray] | None:
        """Return (network input crop, raw crop for quality) or None if the box is empty."""
        s = self.settings
        ibox = expand_box(box, s.context_margin, image.shape[:2], square=s.square_crop)
        if ibox is None:
            return None
        raw = crop(image, ibox)
        return resize_crop(raw, s.input_size, s.resize_mode), raw

    def encode(self, crops: Sequence[ImageArray]) -> npt.NDArray[np.float32]:
        """``len(crops)`` crops -> ``(N, D)`` features (not normalised), batched."""
        s = self.settings
        feats: list[npt.NDArray[np.float32]] = []
        for start in range(0, len(crops), s.batch_size):
            batch = to_batch(crops[start : start + s.batch_size], s.mean, s.std)
            f = self.backend(batch)
            if s.flip_tta:
                f = (f + self.backend(np.ascontiguousarray(batch[..., ::-1]))) / 2.0
            feats.append(np.asarray(f, dtype=np.float32))
        out = np.concatenate(feats)
        if self.projection is not None:
            if out.shape[1] != self.projection.shape[0]:
                raise ValueError(
                    f"projection expects {self.projection.shape[0]}-d features, "
                    f"backend produced {out.shape[1]}-d"
                )
            out = out @ self.projection
        return out


def _make_embedding(
    raw: npt.NDArray[np.float32], model: str, modality: Modality, quality: float
) -> Embedding | None:
    if not np.all(np.isfinite(raw)) or float(np.linalg.norm(raw)) < 1e-12:
        return None
    return Embedding.from_raw(raw, model, modality, quality=quality)


class _PetEmbedderBase:
    _modality: Modality

    def __init__(
        self,
        backend: FeatureBackend,
        settings: _PetSettingsBase,
        projection: npt.NDArray[np.float32] | None = None,
    ) -> None:
        self.settings = settings
        self._encoder = _CropEncoder(backend, settings, projection)

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    def supports(self, cls: str) -> bool:
        return cls in self.settings.classes

    def _embed_regions(
        self,
        frame: Frame,
        regions: Sequence[tuple[FloatArray, float] | None],
    ) -> list[Embedding | None]:
        """Embed one optional ``(box, quality_multiplier)`` per detection."""
        s = self.settings
        out: list[Embedding | None] = [None] * len(regions)
        idx: list[int] = []
        crops: list[ImageArray] = []
        quals: list[float] = []
        hw = (frame.height, frame.width)
        for i, region in enumerate(regions):
            if region is None:
                continue
            box, q_mult = region
            if min(float(box[2] - box[0]), float(box[3] - box[1])) < s.min_side_px:
                continue
            prepared = self._encoder.prepare(frame.image, box)
            if prepared is None:
                continue
            net_crop, raw_crop = prepared
            q = q_mult * quality_score(raw_crop, box, hw, s.min_side_px, s.good_side_px, s.blur_ref)
            if q < s.min_quality:
                continue
            idx.append(i)
            crops.append(net_crop)
            quals.append(float(np.clip(q, 0.0, 1.0)))
        if not crops:
            return out
        feats = self._encoder.encode(crops)
        for row, i, q in zip(feats, idx, quals, strict=True):
            out[i] = _make_embedding(row, self.model_name, self._modality, q)
        return out


# --- Body -------------------------------------------------------------------------------


class PetBodyEmbedder(_PetEmbedderBase):
    """Whole-animal appearance embedding (``Modality.PET_BODY``).

    Args:
        backend: feature extractor (:class:`OnnxBackend`, :class:`TorchBackend` or any
            callable ``(N, 3, H, W) -> (N, D)``).
        settings: :class:`PetBodySettings` (``model_name`` is required).
        projection: optional ``(D, D')`` matrix applied to the backbone features before
            normalisation (e.g. a head trained with ``eval/pet/finetune.py``).
    """

    _modality = Modality.PET_BODY

    def __init__(
        self,
        backend: FeatureBackend,
        settings: PetBodySettings,
        projection: npt.NDArray[np.float32] | None = None,
    ) -> None:
        super().__init__(backend, settings, projection)

    @classmethod
    def from_onnx(
        cls,
        model_path: str | Path,
        settings: PetBodySettings,
        providers: Sequence[str] | None = None,
        projection_path: str | Path | None = None,
    ) -> PetBodyEmbedder:
        backend = OnnxBackend(model_path, providers=providers)
        proj = None if projection_path is None else load_projection(projection_path)
        return cls(backend, settings, proj)

    @classmethod
    def from_timm(
        cls,
        arch: str,
        weights_path: str | Path,
        settings: PetBodySettings,
        device: str | None = None,
        projection_path: str | Path | None = None,
    ) -> PetBodyEmbedder:
        """E.g. ``arch="vit_small_patch14_dinov2.lvd142m"`` with its local safetensors."""
        img_size = settings.input_size[0] if "vit" in arch else None
        backend = TorchBackend.from_timm(arch, weights_path, img_size=img_size, device=device)
        proj = None if projection_path is None else load_projection(projection_path)
        return cls(backend, settings, proj)

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        regions: list[tuple[FloatArray, float] | None] = [
            (d.bbox_xyxy, 1.0) if self.supports(d.cls) else None for d in detections
        ]
        return self._embed_regions(frame, regions)


# --- Face -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FaceRegion:
    """A pet face located inside a detection."""

    bbox_xyxy: FloatArray
    """Face box in *frame* pixel coordinates."""

    confidence: float = 1.0


@runtime_checkable
class FaceRegionProvider(Protocol):
    """Locates the face of an animal detection (pet-face detector, keypoints, ...)."""

    def locate(self, frame: Frame, detection: Detection) -> FaceRegion | None: ...


class KeypointFaceRegionProvider:
    """Face box from head keypoints of an animal-pose model (e.g. a YOLO-pose model
    trained on a dog-pose dataset). The detection must carry ``keypoints`` ``(K, 3)``.

    The box spans the visible head keypoints (eyes, nose, ear bases, ...) and is grown by
    ``pad`` times its size so the muzzle and ears are included. Indices depend on the
    keypoint layout of the model in use, so they are required arguments.
    """

    def __init__(
        self,
        head_indices: Sequence[int],
        min_visible: int = 3,
        min_visibility: float = 0.5,
        pad: float = 0.35,
    ) -> None:
        if not head_indices:
            raise ValueError("head_indices must not be empty")
        self._idx = list(head_indices)
        self._min_visible = min_visible
        self._min_vis = min_visibility
        self._pad = pad

    def locate(self, frame: Frame, detection: Detection) -> FaceRegion | None:
        kp = detection.keypoints
        if kp is None or kp.ndim != 2 or kp.shape[1] < 3 or max(self._idx) >= kp.shape[0]:
            return None
        head = kp[self._idx]
        vis = head[head[:, 2] >= self._min_vis]
        if len(vis) < self._min_visible:
            return None
        x1, y1 = float(np.min(vis[:, 0])), float(np.min(vis[:, 1]))
        x2, y2 = float(np.max(vis[:, 0])), float(np.max(vis[:, 1]))
        side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * self._pad)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        box = np.array(
            [
                max(0.0, cx - side / 2.0),
                max(0.0, cy - side / 2.0),
                min(float(frame.width), cx + side / 2.0),
                min(float(frame.height), cy + side / 2.0),
            ],
            dtype=np.float64,
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return FaceRegion(box, float(np.clip(vis[:, 2].mean(), 0.0, 1.0)))


class PetFaceEmbedder(_PetEmbedderBase):
    """Pet face embedding (``Modality.PET_FACE``), optional second modality.

    Returns None for every detection when ``face_provider`` is None or finds no face.
    The quality is the crop quality times the provider confidence.
    """

    _modality = Modality.PET_FACE

    def __init__(
        self,
        backend: FeatureBackend,
        settings: PetFaceSettings,
        face_provider: FaceRegionProvider | None = None,
        projection: npt.NDArray[np.float32] | None = None,
    ) -> None:
        super().__init__(backend, settings, projection)
        self._face_settings = settings
        self.face_provider = face_provider

    @classmethod
    def from_onnx(
        cls,
        model_path: str | Path,
        settings: PetFaceSettings,
        face_provider: FaceRegionProvider | None = None,
        providers: Sequence[str] | None = None,
    ) -> PetFaceEmbedder:
        return cls(OnnxBackend(model_path, providers=providers), settings, face_provider)

    @property
    def available(self) -> bool:
        return self.face_provider is not None

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        provider = self.face_provider
        if provider is None:
            return [None] * len(detections)
        regions: list[tuple[FloatArray, float] | None] = []
        for det in detections:
            face = provider.locate(frame, det) if self.supports(det.cls) else None
            if face is None or face.confidence < self._face_settings.min_region_confidence:
                regions.append(None)
            else:
                regions.append((np.asarray(face.bbox_xyxy, dtype=np.float64), face.confidence))
        return self._embed_regions(frame, regions)
