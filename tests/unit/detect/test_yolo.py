"""YOLO wrapper tests with a fake model: no ultralytics or weights needed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from recognar.core.config import DetectorConfig
from recognar.core.interfaces import Detector
from recognar.core.types import Frame
from recognar.detect.yolo import YoloDetector, results_to_detections

NAMES = {0: "person", 1: "bicycle", 16: "dog"}


@dataclass
class FakeBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray
    id: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass
class FakeKeypoints:
    data: np.ndarray


@dataclass
class FakeResult:
    boxes: FakeBoxes | None
    keypoints: FakeKeypoints | None = None


@dataclass
class FakeModel:
    names: dict[int, str]
    result: FakeResult
    calls: list[dict[str, Any]] = field(default_factory=list)

    def track(self, image: np.ndarray, **kwargs: Any) -> list[FakeResult]:
        self.calls.append(kwargs)
        return [self.result]


def _boxes(with_ids: bool = True) -> FakeBoxes:
    return FakeBoxes(
        xyxy=np.array([[10.0, 20.0, 50.0, 80.0], [-5.0, 0.0, 700.0, 500.0]]),
        conf=np.array([0.9, 0.4]),
        cls=np.array([0.0, 16.0]),
        id=np.array([3.0, 8.0]) if with_ids else None,
    )


def test_conversion_maps_names_ids_and_clips() -> None:
    dets = results_to_detections(FakeResult(_boxes()), NAMES, (480, 640))
    assert [d.cls for d in dets] == ["person", "dog"]
    assert [d.track_id for d in dets] == [3, 8]
    np.testing.assert_allclose(dets[1].bbox_xyxy, [0.0, 0.0, 640.0, 480.0])
    assert dets[0].score == pytest.approx(0.9)


def test_conversion_without_ids_or_boxes() -> None:
    dets = results_to_detections(FakeResult(_boxes(with_ids=False)), NAMES, (480, 640))
    assert all(d.track_id is None for d in dets)
    assert results_to_detections(FakeResult(None), NAMES, (480, 640)) == []


def test_conversion_keeps_keypoints() -> None:
    kp = np.random.default_rng(0).random((2, 17, 3))
    dets = results_to_detections(FakeResult(_boxes(), FakeKeypoints(kp)), NAMES, (480, 640))
    assert dets[0].keypoints is not None and dets[0].keypoints.shape == (17, 3)


def test_detector_tracks_with_persist_and_class_filter(frame: Frame) -> None:
    model = FakeModel(NAMES, FakeResult(_boxes()))
    det = YoloDetector(DetectorConfig(confidence=0.3), classes=["dog", "person"], model=model)
    assert isinstance(det, Detector)
    assert list(det.class_names) == ["person", "bicycle", "dog"]

    assert len(det.detect(frame)) == 2
    det.detect(frame)
    det.reset()
    det.detect(frame)

    assert [c["persist"] for c in model.calls] == [False, True, False]
    assert model.calls[0]["classes"] == [0, 16]
    assert model.calls[0]["conf"] == 0.3


def test_detector_rejects_unknown_class() -> None:
    model = FakeModel(NAMES, FakeResult(None))
    with pytest.raises(ValueError, match="traffic light"):
        YoloDetector(DetectorConfig(), classes=["traffic light"], model=model)
