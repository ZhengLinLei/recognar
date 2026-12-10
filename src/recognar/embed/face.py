"""Face embeddings for people: long-term identity evidence (WP-C).

Pipeline per frame, for every ``person`` detection:

1. **Head region**: from YOLO-pose head keypoints when available (also used as a cheap
   "face not visible" gate: nose and both eyes invisible -> back of the head -> None),
   otherwise the top part of the person bbox.
2. **Face detection** inside each head region (all regions of the frame in one
   ``FaceDetector.detect`` call). The best face whose centre lies inside the person bbox
   is kept.
3. **Alignment**: least-squares similarity transform from the 5 detected landmarks to the
   ArcFace 112x112 template, warped from the full frame (no double resampling).
4. **Quality** (``quality.face_quality``): size, blur, frontalness, detector score.
   Faces smaller than ``min_face_px`` or below ``min_quality`` give None.
5. **Recognition**: every surviving aligned face of the frame in one
   ``FaceRecognizer.embed`` call; L2-normalised ``float32`` embeddings.

Backends are pluggable through the ``FaceDetector`` / ``FaceRecognizer`` protocols:

* ``ScrfdDetector``  - InsightFace SCRFD ONNX (onnxruntime), e.g. ``det_10g.onnx``.
* ``YuNetDetector``  - OpenCV Zoo YuNet ONNX through ``cv2.FaceDetectorYN`` (MIT licence).
* ``OnnxFaceRecognizer`` - any 112x112 ArcFace-style ONNX model; presets ``"arcface"``
  (InsightFace ``w600k_r50.onnx`` etc.) and ``"sface"`` (OpenCV Zoo SFace, Apache-2.0).

See ``docs/modules/person.md`` for model choices and licences.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.types import Detection, Embedding, FloatArray, Frame, ImageArray, Modality
from recognar.embed import _crops
from recognar.embed.quality import FaceQualitySettings, face_quality
from recognar.weights import missing_weight_message

# COCO keypoint indices (YOLO-pose order).
KPT_NOSE, KPT_LEFT_EYE, KPT_RIGHT_EYE, KPT_LEFT_EAR, KPT_RIGHT_EAR = 0, 1, 2, 3, 4
_HEAD_KPTS = (KPT_NOSE, KPT_LEFT_EYE, KPT_RIGHT_EYE, KPT_LEFT_EAR, KPT_RIGHT_EAR)


# --- backend protocols ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FaceBox:
    """One detected face, in the coordinates of the image given to the detector."""

    bbox: FloatArray
    """``[x1, y1, x2, y2]``."""

    score: float
    landmarks: FloatArray
    """``(5, 2)``: eye (image left), eye (image right), nose, mouth corner (image left),
    mouth corner (image right)."""

    @property
    def short_side(self) -> float:
        return float(min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))

    def shifted(self, dx: float, dy: float) -> FaceBox:
        off = np.array([dx, dy], dtype=np.float64)
        return FaceBox(
            bbox=self.bbox + np.concatenate([off, off]),
            score=self.score,
            landmarks=self.landmarks + off,
        )


@runtime_checkable
class FaceDetector(Protocol):
    """Finds faces with 5 landmarks. One result list per input image."""

    @property
    def name(self) -> str: ...

    def detect(self, images: Sequence[ImageArray]) -> list[list[FaceBox]]: ...


@runtime_checkable
class FaceRecognizer(Protocol):
    """Maps aligned ``input_size`` x ``input_size`` BGR faces to raw embeddings."""

    @property
    def model_name(self) -> str:
        """Identifier with version; embeddings of different names are never compared."""
        ...

    @property
    def input_size(self) -> int: ...

    def embed(self, faces: Sequence[ImageArray]) -> FloatArray:
        """``(N, D)`` raw (not necessarily normalised) embeddings."""
        ...


# --- SCRFD (InsightFace) --------------------------------------------------------------


def nms(boxes: FloatArray, scores: FloatArray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices, highest score first."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        order = rest[iou <= iou_threshold]
    return keep


def scrfd_anchor_centers(height: int, width: int, stride: int, num_anchors: int) -> FloatArray:
    """Anchor centres (x, y) of one SCRFD feature map, ``num_anchors`` per cell."""
    fh, fw = math.ceil(height / stride), math.ceil(width / stride)
    ys, xs = np.mgrid[:fh, :fw]
    centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float64) * stride
    if num_anchors > 1:
        centers = np.repeat(centers, num_anchors, axis=0)
    return centers


def decode_scrfd(
    outputs: Sequence[FloatArray],
    input_height: int,
    input_width: int,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.4,
) -> list[FaceBox]:
    """Decode raw SCRFD outputs (InsightFace export layout) into faces in input pixels.

    The outputs are ``[scores_s..., bbox_s..., kps_s...]`` per stride, with 3 strides
    (8, 16, 32; 2 anchors per cell) or 5 strides (8..128; 1 anchor). Distances are in
    stride units. Models without keypoint heads are rejected (alignment needs them).
    """
    n = len(outputs)
    strides: tuple[int, ...]
    if n == 9:
        strides, num_anchors = (8, 16, 32), 2
    elif n == 15:
        strides, num_anchors = (8, 16, 32, 64, 128), 1
    else:
        raise ValueError(
            f"unsupported SCRFD output layout ({n} outputs); a model with 5-point "
            "keypoints (9 or 15 outputs) is required"
        )
    fmc = len(strides)
    all_boxes: list[FloatArray] = []
    all_scores: list[FloatArray] = []
    all_kps: list[FloatArray] = []
    for i, stride in enumerate(strides):
        scores = np.asarray(outputs[i], dtype=np.float64).reshape(-1)
        bbox = np.asarray(outputs[i + fmc], dtype=np.float64).reshape(-1, 4) * stride
        kps = np.asarray(outputs[i + 2 * fmc], dtype=np.float64).reshape(-1, 10) * stride
        centers = scrfd_anchor_centers(input_height, input_width, stride, num_anchors)
        if len(centers) != len(scores):
            raise ValueError(
                f"stride {stride}: {len(scores)} scores for {len(centers)} anchors; "
                "check the detector input size"
            )
        keep = scores >= score_threshold
        if not keep.any():
            continue
        c = centers[keep]
        d = bbox[keep]
        boxes = np.stack(
            [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=1
        )
        k = kps[keep].reshape(-1, 5, 2) + c[:, None, :]
        all_boxes.append(boxes)
        all_scores.append(scores[keep])
        all_kps.append(k)
    if not all_boxes:
        return []
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    kps_all = np.concatenate(all_kps)
    return [
        FaceBox(bbox=boxes[i], score=float(scores[i]), landmarks=kps_all[i])
        for i in nms(boxes, scores, nms_threshold)
    ]


class ScrfdDetector:
    """InsightFace SCRFD face detector (ONNX, onnxruntime).

    Input: RGB, ``(x - 127.5) / 128``, letterboxed into ``input_size`` (used when the
    model has dynamic spatial dims; a static model's own size wins).

    Licence: InsightFace code is MIT, but its *pretrained weights* (e.g. ``det_10g.onnx``
    from ``buffalo_l``, ``scrfd_2.5g_bnkps``) are for non-commercial research only.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        input_size: tuple[int, int] = (320, 320),
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        trt_cache_dir: str | None = None,
    ) -> None:
        self._session = _crops.create_session(model_path, device, trt_cache_dir)
        shape = self._session.get_inputs()[0].shape
        h, w = shape[2], shape[3]
        if isinstance(h, int) and isinstance(w, int):
            input_size = (w, h)
        self._input_w, self._input_h = input_size
        self._score_threshold = score_threshold
        self._nms_threshold = nms_threshold
        self._input_name = self._session.get_inputs()[0].name
        self._name = f"scrfd:{Path(model_path).stem}"

    @property
    def name(self) -> str:
        return self._name

    def detect(self, images: Sequence[ImageArray]) -> list[list[FaceBox]]:
        results: list[list[FaceBox]] = []
        for image in images:
            canvas, scale = _crops.letterbox(image, self._input_w, self._input_h)
            blob = _crops.to_nchw([canvas], (127.5, 127.5, 127.5), (128.0, 128.0, 128.0))
            outs = self._session.run(None, {self._input_name: blob})
            faces = decode_scrfd(
                [o[0] if o.ndim == 3 else o for o in outs],
                self._input_h,
                self._input_w,
                self._score_threshold,
                self._nms_threshold,
            )
            results.append([FaceBox(f.bbox / scale, f.score, f.landmarks / scale) for f in faces])
        return results


class YuNetDetector:
    """OpenCV Zoo YuNet face detector through ``cv2.FaceDetectorYN`` (MIT licence).

    Runs at each image's native size. ``cv2`` DNN uses the CPU unless OpenCV was built
    with CUDA (then pass ``backend_id`` / ``target_id``).
    """

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 50,
        backend_id: int = 0,
        target_id: int = 0,
    ) -> None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(missing_weight_message(p, "face model"))
        cv2 = _crops._cv2()
        self._det = cv2.FaceDetectorYN.create(
            str(p), "", (320, 320), score_threshold, nms_threshold, top_k, backend_id, target_id
        )
        self._name = f"yunet:{p.stem}"

    @property
    def name(self) -> str:
        return self._name

    def detect(self, images: Sequence[ImageArray]) -> list[list[FaceBox]]:
        results: list[list[FaceBox]] = []
        for image in images:
            h, w = image.shape[:2]
            self._det.setInputSize((w, h))
            _, faces = self._det.detect(np.ascontiguousarray(image))
            out: list[FaceBox] = []
            for row in [] if faces is None else np.asarray(faces, dtype=np.float64):
                x, y, bw, bh = row[:4]
                out.append(
                    FaceBox(
                        bbox=np.array([x, y, x + bw, y + bh]),
                        score=float(np.clip(row[14], 0.0, 1.0)),
                        landmarks=row[4:14].reshape(5, 2).copy(),
                    )
                )
            results.append(out)
        return results


# --- recogniser -----------------------------------------------------------------------

RecognizerPreset = Literal["arcface", "sface"]

_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    # InsightFace ArcFace family (w600k_r50, glintr100, ...): RGB, (x - 127.5) / 127.5.
    "arcface": ((127.5, 127.5, 127.5), (127.5, 127.5, 127.5)),
    # OpenCV Zoo SFace: RGB, raw 0..255 (as cv2.FaceRecognizerSF feeds it).
    "sface": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
}


class OnnxFaceRecognizer:
    """ArcFace-style recogniser on aligned 112x112 faces (onnxruntime), batched.

    Args:
        model_path: ONNX file with one ``(N, 3, 112, 112)`` input and one ``(N, D)`` output.
        preset: input normalisation, ``"arcface"`` or ``"sface"``.
        model_name: defaults to ``<stem>@<sha256 prefix>`` of the file.
        max_batch: chunk size for models with a dynamic batch dimension.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        preset: RecognizerPreset = "arcface",
        model_name: str | None = None,
        max_batch: int = 32,
        trt_cache_dir: str | None = None,
    ) -> None:
        if preset not in _PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(_PRESETS)}")
        self._session = _crops.create_session(model_path, device, trt_cache_dir)
        self._mean, self._std = _PRESETS[preset]
        self._max_batch = max_batch
        self._model_name = model_name or _crops.default_model_name(model_path)
        shape = self._session.get_inputs()[0].shape
        self._size = shape[2] if isinstance(shape[2], int) else _crops.ARCFACE_SIZE

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def input_size(self) -> int:
        return int(self._size)

    def embed(self, faces: Sequence[ImageArray]) -> FloatArray:
        if not faces:
            return np.zeros((0, 0), dtype=np.float32)
        batch = _crops.to_nchw(list(faces), self._mean, self._std)
        return _crops.run_batched(self._session, batch, self._max_batch)[0].reshape(len(faces), -1)


# --- embedder -------------------------------------------------------------------------


class FaceEmbedderSettings(BaseModel):
    """Settings of ``FaceEmbedder`` (module-local until wired into ``core/config.py``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classes: tuple[str, ...] = ("person",)
    """Detector classes this embedder handles."""

    min_face_px: float = Field(default=32.0, gt=0)
    """Faces whose bbox short side is smaller than this give None."""

    min_quality: float = Field(default=0.3, ge=0, le=1)
    """Faces with ``face_quality`` below this give None."""

    use_keypoints: bool = True
    """Use YOLO-pose head keypoints (if present) to locate the head and to skip people
    whose face is not visible."""

    keypoint_threshold: float = Field(default=0.5, ge=0, le=1)
    """Keypoint visibility at or above which a keypoint counts as visible."""

    head_fraction: float = Field(default=0.4, gt=0, le=1)
    """Without keypoints the head region spans the top ``max(bbox_w, head_fraction *
    bbox_h)`` of the person box (whole box for close-ups)."""

    region_margin: float = Field(default=0.1, ge=0)
    """Head region padding as a fraction of its size."""

    flip_augment: bool = False
    """Also embed the mirrored face and average (slightly more robust, 2x recogniser cost)."""

    quality: FaceQualitySettings = Field(default_factory=FaceQualitySettings)


def head_region(
    det: Detection,
    image_width: int,
    image_height: int,
    settings: FaceEmbedderSettings,
) -> tuple[int, int, int, int] | None:
    """Integer image box where the face of ``det`` should be, or None if the pose
    keypoints say the face is not visible (or the region is empty)."""
    x1, y1, x2, y2 = (float(v) for v in det.bbox_xyxy)
    bw, bh = x2 - x1, y2 - y1
    kp = det.keypoints
    if settings.use_keypoints and kp is not None and kp.ndim == 2 and kp.shape[0] >= 5:
        vis = kp[:5, 2] if kp.shape[1] >= 3 else np.ones(5)
        thr = settings.keypoint_threshold
        if max(vis[KPT_NOSE], vis[KPT_LEFT_EYE], vis[KPT_RIGHT_EYE]) < thr:
            return None  # back of the head, or head outside the image
        pts = np.asarray([kp[i, :2] for i in _HEAD_KPTS if vis[i] >= thr], dtype=np.float64)
        cx, cy = pts.mean(axis=0)
        extent = float(np.max(np.ptp(pts, axis=0))) if len(pts) > 1 else 0.0
        side = max(3.0 * extent, 0.6 * bw) * (1.0 + settings.region_margin)
        region = np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2])
    else:
        rh = min(bh, max(bw, settings.head_fraction * bh))
        mx, my = settings.region_margin * bw, settings.region_margin * rh
        region = np.array([x1 - mx, y1 - my, x2 + mx, y1 + rh + my])
    return _crops.clip_box(region, image_width, image_height)


def _select_face(faces: Sequence[FaceBox], det: Detection) -> FaceBox | None:
    """Highest-scoring face whose centre lies inside the person box."""
    x1, y1, x2, y2 = (float(v) for v in det.bbox_xyxy)
    best: FaceBox | None = None
    for f in faces:
        cx = float(f.bbox[0] + f.bbox[2]) / 2.0
        cy = float(f.bbox[1] + f.bbox[3]) / 2.0
        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
            continue
        if best is None or f.score > best.score:
            best = f
    return best


@dataclass(frozen=True, slots=True)
class _FaceSample:
    index: int
    aligned: ImageArray
    quality: float


class FaceEmbedder:
    """``Embedder`` for ``Modality.FACE`` (see module docstring)."""

    def __init__(
        self,
        detector: FaceDetector,
        recognizer: FaceRecognizer,
        settings: FaceEmbedderSettings | None = None,
    ) -> None:
        self._detector = detector
        self._recognizer = recognizer
        self._settings = settings or FaceEmbedderSettings()

    @property
    def modality(self) -> Modality:
        return Modality.FACE

    @property
    def model_name(self) -> str:
        return self._recognizer.model_name

    @property
    def settings(self) -> FaceEmbedderSettings:
        return self._settings

    def supports(self, cls: str) -> bool:
        return cls in self._settings.classes

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        image = frame.image
        h, w = image.shape[:2]
        cfg = self._settings

        regions: list[tuple[int, tuple[int, int, int, int]]] = []
        for i, det in enumerate(detections):
            if not self.supports(det.cls):
                continue
            box = head_region(det, w, h, cfg)
            if box is None or min(box[2] - box[0], box[3] - box[1]) < cfg.min_face_px:
                continue
            regions.append((i, box))

        samples: list[_FaceSample] = []
        if regions:
            found = self._detector.detect([_crops.crop(image, box) for _, box in regions])
            for (i, box), faces in zip(regions, found, strict=True):
                shifted = [f.shifted(box[0], box[1]) for f in faces]
                face = _select_face(shifted, detections[i])
                if face is not None:
                    sample = self._prepare(image, face, i)
                    if sample is not None:
                        samples.append(sample)

        out: list[Embedding | None] = [None] * len(detections)
        for sample, emb in zip(samples, self._recognize(samples), strict=True):
            out[sample.index] = emb
        return out

    def embed_image(self, image: ImageArray) -> Embedding | None:
        """Embed the most prominent face of a whole image (enrolment photos, face
        verification benchmarks). Picks the face with the largest ``score * area``."""
        faces = self._detector.detect([image])[0]
        if not faces:
            return None
        face = max(faces, key=lambda f: f.score * f.short_side**2)
        sample = self._prepare(image, face, 0)
        if sample is None:
            return None
        return self._recognize([sample])[0]

    def _prepare(self, image: ImageArray, face: FaceBox, index: int) -> _FaceSample | None:
        cfg = self._settings
        if face.short_side < cfg.min_face_px:
            return None
        aligned, _ = _crops.align_face(image, face.landmarks, self._recognizer.input_size)
        q = face_quality(
            aligned,
            face.short_side,
            face.landmarks,
            float(np.clip(face.score, 0.0, 1.0)),
            cfg.quality,
        )
        if q < cfg.min_quality:
            return None
        return _FaceSample(index=index, aligned=aligned, quality=q)

    def _recognize(self, samples: Sequence[_FaceSample]) -> list[Embedding | None]:
        if not samples:
            return []
        faces = [s.aligned for s in samples]
        if self._settings.flip_augment:
            faces += [np.ascontiguousarray(f[:, ::-1]) for f in faces]
        raw = np.asarray(self._recognizer.embed(faces), dtype=np.float32)
        n = len(samples)
        if raw.ndim != 2 or raw.shape[0] != len(faces):
            raise ValueError(f"recogniser returned shape {raw.shape} for {len(faces)} faces")
        vecs = _crops.l2_normalize_rows(raw[:n])
        if self._settings.flip_augment:
            vecs = vecs + _crops.l2_normalize_rows(raw[n:])
        out: list[Embedding | None] = []
        for s, v in zip(samples, vecs, strict=True):
            if not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) < 1e-6:
                out.append(None)
                continue
            out.append(
                Embedding.from_raw(
                    v, self.model_name, Modality.FACE, float(np.clip(s.quality, 0, 1))
                )
            )
        return out


# --- weights verification -------------------------------------------------------------


def verify_face_models(
    detector_path: str | Path,
    recognizer_path: str | Path,
    device: str | None = "cpu",
    preset: RecognizerPreset = "arcface",
    detector_kind: Literal["scrfd", "yunet"] = "scrfd",
) -> dict[str, Any]:
    """Load both face models, run them on dummy input and check output shapes.

    Returns a summary dict; raises if a model does not load or produces the wrong shape.
    """
    detector: FaceDetector
    if detector_kind == "scrfd":
        detector = ScrfdDetector(detector_path, device)
    else:
        detector = YuNetDetector(detector_path)
    found = detector.detect([np.zeros((240, 320, 3), dtype=np.uint8)])
    if len(found) != 1:
        raise ValueError(f"detector returned {len(found)} result lists for 1 image")

    recognizer = OnnxFaceRecognizer(recognizer_path, device, preset)
    rng = np.random.default_rng(0)
    size = recognizer.input_size
    faces = [rng.integers(0, 256, (size, size, 3), dtype=np.uint8) for _ in range(3)]
    raw = np.asarray(recognizer.embed(faces))
    if raw.ndim != 2 or raw.shape[0] != 3 or raw.shape[1] < 64 or not np.all(np.isfinite(raw)):
        raise ValueError(f"recogniser output has shape {raw.shape}; expected (3, D>=64)")
    return {
        "detector": detector.name,
        "faces_on_blank_image": len(found[0]),
        "recognizer": recognizer.model_name,
        "input_size": size,
        "embedding_dim": int(raw.shape[1]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m recognar.embed.face DETECTOR.onnx RECOGNIZER.onnx`` - verify weights."""
    parser = argparse.ArgumentParser(description="Verify face detector + recogniser weights.")
    parser.add_argument("detector")
    parser.add_argument("recognizer")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preset", choices=sorted(_PRESETS), default="arcface")
    parser.add_argument("--detector-kind", choices=["scrfd", "yunet"], default="scrfd")
    args = parser.parse_args(argv)
    info = verify_face_models(
        args.detector, args.recognizer, args.device, args.preset, args.detector_kind
    )
    for key, value in info.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
