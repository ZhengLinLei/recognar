from __future__ import annotations

import numpy as np
import pytest

from recognar.core.types import (
    CameraIntrinsics,
    Detection,
    Domain,
    Embedding,
    Frame,
    IdentityObservation,
    Mobility,
    Modality,
    Pose,
)


def test_intrinsics_matrix(intrinsics: CameraIntrinsics) -> None:
    K = intrinsics.matrix
    assert K.shape == (3, 3)
    assert K[0, 0] == 500.0 and K[1, 2] == 240.0


def test_intrinsics_rejects_bad_focal() -> None:
    with pytest.raises(ValueError):
        CameraIntrinsics(fx=0, fy=1, cx=0, cy=0, width=10, height=10)


def test_frame_shape_validation() -> None:
    with pytest.raises(ValueError, match="HxWx3"):
        Frame(image=np.zeros((10, 10), dtype=np.uint8), timestamp=0.0)
    with pytest.raises(ValueError, match="depth shape"):
        Frame(
            image=np.zeros((10, 10, 3), dtype=np.uint8),
            timestamp=0.0,
            depth=np.zeros((5, 5)),
        )


def test_frame_size(frame: Frame) -> None:
    assert (frame.width, frame.height) == (640, 480)


def test_pose_validation_and_accessors() -> None:
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    pose = Pose(timestamp=1.0, T_world_cam=T)
    np.testing.assert_allclose(pose.translation, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        Pose(timestamp=1.0, T_world_cam=np.eye(3))


def test_detection_geometry(person_detection: Detection) -> None:
    np.testing.assert_allclose(person_detection.center, [150.0, 225.0])
    assert person_detection.area == 100.0 * 350.0


@pytest.mark.parametrize(
    ("bbox", "score"),
    [([10, 10, 5, 20], 0.5), ([0, 0, 1, 1], 1.5), ([0, 0, 1], 0.5)],
)
def test_detection_rejects_invalid(bbox: list[float], score: float) -> None:
    with pytest.raises(ValueError):
        Detection(bbox_xyxy=np.array(bbox, dtype=float), cls="x", score=score)


def test_embedding_from_raw_normalises() -> None:
    emb = Embedding.from_raw([3.0, 4.0], model="m@1", modality=Modality.FACE)
    assert emb.vector.dtype == np.float32
    np.testing.assert_allclose(emb.vector, [0.6, 0.8], rtol=1e-6)
    assert emb.similarity(emb) == pytest.approx(1.0)


def test_embedding_requires_normalised_vector() -> None:
    with pytest.raises(ValueError, match="L2"):
        Embedding(vector=np.array([1.0, 1.0], dtype=np.float32), model="m", modality=Modality.FACE)
    with pytest.raises(ValueError):
        Embedding.from_raw([0.0, 0.0], model="m", modality=Modality.FACE)


def test_embedding_refuses_cross_model_similarity() -> None:
    a = Embedding.from_raw([1.0, 0.0], model="a@1", modality=Modality.BODY)
    b = Embedding.from_raw([1.0, 0.0], model="b@1", modality=Modality.BODY)
    with pytest.raises(ValueError, match="cannot compare"):
        a.similarity(b)


def test_observation_validation() -> None:
    kwargs = dict(
        gid="per-x",
        cls="person",
        domain=Domain.PERSON,
        mobility=Mobility.DYNAMIC,
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        confidence=0.8,
        timestamp=5.0,
        first_seen=1.0,
        last_seen=5.0,
    )
    obs = IdentityObservation(**kwargs)  # type: ignore[arg-type]
    assert obs.evidence == {}
    with pytest.raises(ValueError):
        IdentityObservation(**{**kwargs, "confidence": 2.0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IdentityObservation(**{**kwargs, "first_seen": 9.0})  # type: ignore[arg-type]
