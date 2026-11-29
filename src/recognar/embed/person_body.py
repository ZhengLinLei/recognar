"""Person body / clothing re-identification embeddings: same-day evidence (WP-C).

For every ``person`` detection the bbox crop is resized to 256x128 (H x W), converted to
RGB and ImageNet-normalised, and all crops of a frame go through the ReID backend in one
batch. Crops shorter than ``min_height_px`` or below ``min_quality``
(``quality.body_quality``) give None.

Backends are pluggable through ``BodyReidBackend``; ``OnnxReidBackend`` runs any
torchreid-style ONNX model (OSNet, CLIP-ReID image encoder, ...) with onnxruntime.
See ``docs/modules/person.md`` for model choices, export and licences.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.types import Detection, Embedding, FloatArray, Frame, ImageArray, Modality
from recognar.embed import _crops
from recognar.embed.quality import BodyQualitySettings, body_quality

REID_INPUT_SIZE = (256, 128)  # (height, width): the Market-1501 / torchreid standard


@runtime_checkable
class BodyReidBackend(Protocol):
    """Maps person crops (BGR, any size) to raw embeddings, one batch per call."""

    @property
    def model_name(self) -> str: ...

    def embed(self, crops: Sequence[ImageArray]) -> FloatArray:
        """``(N, D)`` raw embeddings for ``N`` crops."""
        ...


def preprocess_reid(
    crops: Sequence[ImageArray],
    size: tuple[int, int] = REID_INPUT_SIZE,
    mean: tuple[float, float, float] = _crops.IMAGENET_MEAN_RGB,
    std: tuple[float, float, float] = _crops.IMAGENET_STD_RGB,
) -> _crops.F32Array:
    """Resize to ``size`` (H, W), BGR->RGB, scale to [0, 1], normalise, NCHW float32.

    ``mean`` / ``std`` are on the [0, 1] scale (ImageNet by default).
    """
    h, w = size
    resized = [_crops.resize(c, w, h) for c in crops]
    return _crops.to_nchw(
        resized,
        (mean[0] * 255.0, mean[1] * 255.0, mean[2] * 255.0),
        (std[0] * 255.0, std[1] * 255.0, std[2] * 255.0),
    )


class OnnxReidBackend:
    """Person ReID model in ONNX (onnxruntime), e.g. OSNet exported from torchreid.

    Args:
        model_path: ONNX file, input ``(N, 3, H, W)``, first output ``(N, D)``.
        device: ``cpu``, ``cuda[:N]``, ``tensorrt[:N]``, ``coreml`` / ``mps`` or None (auto).
        input_size: (H, W) when the model has dynamic spatial dims; a static model's
            own size wins.
        mean, std: normalisation on the [0, 1] scale (ImageNet by default; CLIP-ReID
            uses the CLIP values ``(0.481, 0.458, 0.408)`` / ``(0.269, 0.261, 0.276)``).
        model_name: defaults to ``<stem>@<sha256 prefix>`` of the file.
        max_batch: chunk size for models with a dynamic batch dimension.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        input_size: tuple[int, int] = REID_INPUT_SIZE,
        mean: tuple[float, float, float] = _crops.IMAGENET_MEAN_RGB,
        std: tuple[float, float, float] = _crops.IMAGENET_STD_RGB,
        model_name: str | None = None,
        max_batch: int = 32,
        trt_cache_dir: str | None = None,
    ) -> None:
        self._session = _crops.create_session(model_path, device, trt_cache_dir)
        shape = self._session.get_inputs()[0].shape
        if isinstance(shape[2], int) and isinstance(shape[3], int):
            input_size = (shape[2], shape[3])
        self._size = input_size
        self._mean, self._std = mean, std
        self._max_batch = max_batch
        self._model_name = model_name or _crops.default_model_name(model_path)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def input_size(self) -> tuple[int, int]:
        return self._size

    @property
    def providers(self) -> list[str]:
        return list(self._session.get_providers())

    def embed(self, crops: Sequence[ImageArray]) -> FloatArray:
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        batch = preprocess_reid(crops, self._size, self._mean, self._std)
        return _crops.run_batched(self._session, batch, self._max_batch)[0].reshape(len(crops), -1)


class PersonBodySettings(BaseModel):
    """Settings of ``PersonBodyEmbedder`` (module-local until wired into ``core/config.py``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classes: tuple[str, ...] = ("person",)
    min_height_px: float = Field(default=48.0, gt=0)
    """Boxes (clipped to the image) shorter than this give None."""

    min_width_px: float = Field(default=16.0, gt=0)
    min_quality: float = Field(default=0.2, ge=0, le=1)
    """Crops with ``body_quality`` below this give None."""

    flip_augment: bool = False
    """Also embed the mirrored crop and average (standard ReID test-time augmentation)."""

    quality: BodyQualitySettings = Field(default_factory=BodyQualitySettings)


class PersonBodyEmbedder:
    """``Embedder`` for ``Modality.BODY`` (see module docstring)."""

    def __init__(
        self,
        backend: BodyReidBackend,
        settings: PersonBodySettings | None = None,
    ) -> None:
        self._backend = backend
        self._settings = settings or PersonBodySettings()

    @property
    def modality(self) -> Modality:
        return Modality.BODY

    @property
    def model_name(self) -> str:
        return self._backend.model_name

    @property
    def settings(self) -> PersonBodySettings:
        return self._settings

    def supports(self, cls: str) -> bool:
        return cls in self._settings.classes

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        image = frame.image
        h, w = image.shape[:2]
        cfg = self._settings
        indices: list[int] = []
        crops: list[ImageArray] = []
        qualities: list[float] = []
        for i, det in enumerate(detections):
            if not self.supports(det.cls):
                continue
            box = _crops.clip_box(det.bbox_xyxy, w, h)
            if box is None:
                continue
            if box[3] - box[1] < cfg.min_height_px or box[2] - box[0] < cfg.min_width_px:
                continue
            q = body_quality(image, det.bbox_xyxy, cfg.quality)
            if q < cfg.min_quality:
                continue
            indices.append(i)
            crops.append(_crops.crop(image, box))
            qualities.append(q)

        out: list[Embedding | None] = [None] * len(detections)
        if not crops:
            return out
        vecs = self.embed_crops(crops)
        for i, v, q in zip(indices, vecs, qualities, strict=True):
            if np.all(np.isfinite(v)) and float(np.linalg.norm(v)) > 1e-6:
                out[i] = Embedding.from_raw(
                    v, self.model_name, Modality.BODY, float(np.clip(q, 0.0, 1.0))
                )
        return out

    def embed_crops(self, crops: Sequence[ImageArray]) -> _crops.F32Array:
        """L2-normalised ``(N, D)`` embeddings of ready-made person crops (no quality
        gating); used for enrolment and ReID benchmarks."""
        batch = list(crops)
        if self._settings.flip_augment:
            batch += [np.ascontiguousarray(c[:, ::-1]) for c in crops]
        raw = np.asarray(self._backend.embed(batch), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != len(batch):
            raise ValueError(f"backend returned shape {raw.shape} for {len(batch)} crops")
        n = len(crops)
        vecs = _crops.l2_normalize_rows(raw[:n])
        if self._settings.flip_augment:
            vecs = _crops.l2_normalize_rows(vecs + _crops.l2_normalize_rows(raw[n:]))
        return vecs


def verify_body_model(model_path: str | Path, device: str | None = "cpu") -> dict[str, Any]:
    """Load a ReID ONNX model, embed a batch of random crops and check the output shape.

    Returns a summary dict; raises if the model does not load or its output is wrong.
    """
    backend = OnnxReidBackend(model_path, device)
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 256, (int(hh), 64, 3), dtype=np.uint8) for hh in (128, 200, 300)]
    raw = np.asarray(backend.embed(crops))
    if raw.ndim != 2 or raw.shape[0] != 3 or raw.shape[1] < 64 or not np.all(np.isfinite(raw)):
        raise ValueError(f"ReID output has shape {raw.shape}; expected (3, D>=64)")
    return {
        "model": backend.model_name,
        "input_size": backend.input_size,
        "embedding_dim": int(raw.shape[1]),
        "providers": backend.providers,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m recognar.embed.person_body MODEL.onnx`` - verify ReID weights."""
    parser = argparse.ArgumentParser(description="Verify person ReID weights.")
    parser.add_argument("model")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    for key, value in verify_body_model(args.model, args.device).items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
