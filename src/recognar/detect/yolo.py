"""Ultralytics YOLO + built-in tracker (ByteTrack / BoT-SORT) behind the ``Detector`` interface.

``ultralytics`` is imported lazily so the rest of Recognar works without it. The conversion
from Ultralytics results to ``Detection`` is a pure function (``results_to_detections``) so it
can be unit-tested without the library or model weights.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from recognar.core.config import DetectorConfig
from recognar.core.types import Detection, FloatArray, Frame
from recognar.weights import missing_weight_message


def _to_numpy(value: Any) -> FloatArray:
    """Torch tensor (any device) or array-like -> numpy float64 array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def results_to_detections(
    result: Any,
    names: Mapping[int, str],
    image_shape: tuple[int, int],
) -> list[Detection]:
    """Convert one Ultralytics ``Results`` object into ``Detection``s.

    Args:
        result: object with ``.boxes`` exposing ``xyxy``, ``conf``, ``cls`` and optionally
            ``id`` (None when the tracker has not assigned ids yet), and optionally
            ``.keypoints.data``.
        names: class index -> class name.
        image_shape: ``(height, width)`` used to clip boxes to the image.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls_idx = _to_numpy(boxes.cls).reshape(-1).astype(int)
    ids_raw = getattr(boxes, "id", None)
    track_ids = None if ids_raw is None else _to_numpy(ids_raw).reshape(-1).astype(int)

    kpts_obj = getattr(result, "keypoints", None)
    kpts = None if kpts_obj is None else _to_numpy(kpts_obj.data)

    h, w = image_shape
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, float(w))
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, float(h))

    detections: list[Detection] = []
    for i in range(len(xyxy)):
        detections.append(
            Detection(
                bbox_xyxy=xyxy[i].copy(),
                cls=names[int(cls_idx[i])],
                score=float(np.clip(conf[i], 0.0, 1.0)),
                track_id=None if track_ids is None else int(track_ids[i]),
                keypoints=None if kpts is None else kpts[i].copy(),
            )
        )
    return detections


class YoloDetector:
    """YOLO detection with persistent short-term tracking across calls.

    Args:
        config: detector settings.
        classes: restrict detection to these class names (None = all classes).
        model: an already-loaded ``ultralytics.YOLO`` (for tests / sharing); otherwise
            ``config.model`` is loaded.
    """

    def __init__(
        self,
        config: DetectorConfig,
        classes: Collection[str] | None = None,
        model: Any | None = None,
    ) -> None:
        self._config = config
        if model is None:
            try:
                from ultralytics import YOLO  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError(
                    "ultralytics is required for YoloDetector: pip install 'recognar[detect]'"
                ) from exc
            # Ultralytics downloads unknown names from the internet: refuse instead.
            if not Path(config.model).is_file():
                raise FileNotFoundError(missing_weight_message(config.model, "detector"))
            model = YOLO(config.model)
        self._model = model
        self._names: dict[int, str] = {int(k): str(v) for k, v in dict(model.names).items()}
        self._class_ids = self._resolve_class_ids(classes)
        self._persist = False  # first call starts a fresh tracker

    def _resolve_class_ids(self, classes: Collection[str] | None) -> list[int] | None:
        if classes is None:
            return None
        by_name = {name: idx for idx, name in self._names.items()}
        unknown = sorted(set(classes) - by_name.keys())
        if unknown:
            raise ValueError(
                f"classes {unknown} are not in model {self._config.model!r}; "
                f"available: {sorted(by_name)}"
            )
        return sorted(by_name[c] for c in classes)

    @property
    def class_names(self) -> Sequence[str]:
        return [self._names[i] for i in sorted(self._names)]

    def detect(self, frame: Frame) -> list[Detection]:
        cfg = self._config
        results = self._model.track(
            frame.image,
            persist=self._persist,
            conf=cfg.confidence,
            iou=cfg.iou,
            imgsz=cfg.image_size,
            tracker=cfg.tracker,
            device=cfg.device,
            classes=self._class_ids,
            verbose=False,
        )
        self._persist = True
        if not results:
            return []
        return results_to_detections(results[0], self._names, (frame.height, frame.width))

    def reset(self) -> None:
        self._persist = False
