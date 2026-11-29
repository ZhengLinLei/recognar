from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from recognar.core.interfaces import Embedder
from recognar.core.types import Detection, Frame, Modality
from recognar.embed._pet_backends import FeatureBackend
from recognar.embed.pet import (
    FaceRegion,
    FaceRegionProvider,
    KeypointFaceRegionProvider,
    PetBodyEmbedder,
    PetBodySettings,
    PetFaceEmbedder,
    PetFaceSettings,
    load_projection,
)

F32 = npt.NDArray[np.float32]


class PoolBackend:
    """Fake backbone: 4x4 average pooling of each channel -> 48-d features."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.input_shapes: list[tuple[int, ...]] = []

    def __call__(self, batch: F32) -> F32:
        self.batch_sizes.append(batch.shape[0])
        self.input_shapes.append(batch.shape)
        n, c, h, w = batch.shape
        pooled = batch.reshape(n, c, 4, h // 4, 4, w // 4).mean(axis=(3, 5))
        return pooled.reshape(n, -1).astype(np.float32) + 0.01


class ConstBackend:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, batch: F32) -> F32:
        return np.full((batch.shape[0], 8), self.value, dtype=np.float32)


def _textured_frame(seed: int = 0) -> Frame:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    return Frame(image=img, timestamp=0.0)


def _det(box: list[float], cls: str = "dog", track_id: int | None = 1) -> Detection:
    return Detection(
        bbox_xyxy=np.array(box, dtype=np.float64), cls=cls, score=0.9, track_id=track_id
    )


def _settings(**kw: object) -> PetBodySettings:
    return PetBodySettings(model_name="fake@1", input_size=(32, 32), **kw)  # type: ignore[arg-type]


def test_protocol_conformance() -> None:
    body = PetBodyEmbedder(PoolBackend(), _settings())
    face = PetFaceEmbedder(PoolBackend(), PetFaceSettings(model_name="fakeface@1"))
    assert isinstance(body, Embedder)
    assert isinstance(face, Embedder)
    assert isinstance(PoolBackend(), FeatureBackend)
    assert body.modality is Modality.PET_BODY
    assert face.modality is Modality.PET_FACE
    assert body.model_name == "fake@1"


def test_supports_configurable_classes() -> None:
    body = PetBodyEmbedder(PoolBackend(), _settings())
    assert body.supports("dog")
    assert body.supports("cat")
    assert not body.supports("person")
    horses = PetBodyEmbedder(PoolBackend(), _settings(classes=frozenset({"horse"})))
    assert horses.supports("horse")
    assert not horses.supports("dog")


def test_settings_validation() -> None:
    with pytest.raises(ValidationError):
        _settings(classes=frozenset({"person"}))
    with pytest.raises(ValidationError):
        _settings(classes=frozenset())
    with pytest.raises(ValidationError):
        _settings(unknown_field=1)
    with pytest.raises(ValidationError):
        _settings(min_side_px=200.0, good_side_px=100.0)
    s = _settings()
    with pytest.raises(ValidationError):
        s.batch_size = 3  # type: ignore[misc]


def test_embed_output_contract_and_none_handling() -> None:
    backend = PoolBackend()
    emb = PetBodyEmbedder(backend, _settings())
    frame = _textured_frame()
    dets = [
        _det([10, 10, 200, 200]),
        _det([100, 100, 300, 260], cls="person"),  # unsupported
        _det([5, 5, 20, 20]),  # too small
        _det([300, 200, 500, 400], cls="cat"),
    ]
    out = emb.embed(frame, dets)
    assert len(out) == 4
    assert out[1] is None
    assert out[2] is None
    for e in (out[0], out[3]):
        assert e is not None
        assert e.vector.dtype == np.float32
        assert e.vector.shape == (48,)
        assert np.linalg.norm(e.vector) == pytest.approx(1.0, abs=1e-5)
        assert e.model == "fake@1"
        assert e.modality is Modality.PET_BODY
        assert 0.0 <= e.quality <= 1.0
    assert backend.input_shapes == [(2, 3, 32, 32)]


def test_empty_detections() -> None:
    backend = PoolBackend()
    emb = PetBodyEmbedder(backend, _settings())
    assert emb.embed(_textured_frame(), []) == []
    assert backend.batch_sizes == []


def test_batching_preserves_order() -> None:
    frame = _textured_frame(1)
    dets = [_det([40.0 * i, 30.0 * i, 40.0 * i + 120, 30.0 * i + 100]) for i in range(7)]
    b1, b3 = PoolBackend(), PoolBackend()
    one = PetBodyEmbedder(b1, _settings(batch_size=1)).embed(frame, dets)
    three = PetBodyEmbedder(b3, _settings(batch_size=3)).embed(frame, dets)
    assert b1.batch_sizes == [1] * 7
    assert b3.batch_sizes == [3, 3, 1]
    for a, b in zip(one, three, strict=True):
        assert a is not None
        assert b is not None
        np.testing.assert_allclose(a.vector, b.vector, atol=1e-6)
    sims = [one[0].similarity(e) for e in one[1:] if e is not None and one[0] is not None]
    assert max(sims) < 0.9999  # different crops -> different embeddings


def test_same_crop_same_embedding_across_frames() -> None:
    frame = _textured_frame(2)
    emb = PetBodyEmbedder(PoolBackend(), _settings())
    a = emb.embed(frame, [_det([50, 60, 250, 300])])[0]
    b = emb.embed(frame, [_det([50, 60, 250, 300], track_id=9)])[0]
    assert a is not None
    assert b is not None
    assert a.similarity(b) == pytest.approx(1.0, abs=1e-6)


def test_flip_tta_runs_backend_twice_and_is_mirror_invariant() -> None:
    img = _textured_frame(3).image.copy()
    mirrored = np.ascontiguousarray(img[:, ::-1])
    backend = PoolBackend()
    emb = PetBodyEmbedder(backend, _settings(flip_tta=True, resize_mode="stretch"))
    a = emb.embed(Frame(image=img, timestamp=0.0), [_det([0, 0, 640, 480])])[0]
    b = emb.embed(Frame(image=mirrored, timestamp=0.0), [_det([0, 0, 640, 480])])[0]
    assert backend.batch_sizes == [1, 1, 1, 1]
    assert a is not None
    assert b is not None
    assert a.similarity(b) == pytest.approx(1.0, abs=1e-4)


def test_min_quality_filters() -> None:
    flat = Frame(image=np.full((480, 640, 3), 90, dtype=np.uint8), timestamp=0.0)
    det = _det([100, 100, 300, 300])
    lenient = PetBodyEmbedder(PoolBackend(), _settings()).embed(flat, [det])[0]
    assert lenient is not None
    assert lenient.quality == pytest.approx(0.1)
    strict = PetBodyEmbedder(PoolBackend(), _settings(min_quality=0.5)).embed(flat, [det])
    assert strict == [None]


def test_non_finite_or_zero_features_give_none() -> None:
    frame = _textured_frame()
    det = _det([10, 10, 200, 200])
    assert PetBodyEmbedder(ConstBackend(float("nan")), _settings()).embed(frame, [det]) == [None]
    assert PetBodyEmbedder(ConstBackend(0.0), _settings()).embed(frame, [det]) == [None]


def test_projection_applied(tmp_path: Path) -> None:
    proj = np.random.default_rng(0).standard_normal((48, 16)).astype(np.float32)
    path = tmp_path / "proj.npy"
    np.save(path, proj)
    loaded = load_projection(path)
    emb = PetBodyEmbedder(PoolBackend(), _settings(), projection=loaded)
    e = emb.embed(_textured_frame(), [_det([10, 10, 200, 200])])[0]
    assert e is not None
    assert e.vector.shape == (16,)
    bad = PetBodyEmbedder(PoolBackend(), _settings(), projection=loaded[:10])
    with pytest.raises(ValueError, match="projection"):
        bad.embed(_textured_frame(), [_det([10, 10, 200, 200])])
    np.save(tmp_path / "bad.npy", np.zeros(3))
    with pytest.raises(ValueError):
        load_projection(tmp_path / "bad.npy")


# --- Face --------------------------------------------------------------------------------


class FakeFaceProvider:
    """Face = top-left quarter of the box for dogs with an even track id."""

    def __init__(self, confidence: float = 0.9) -> None:
        self.confidence = confidence

    def locate(self, frame: Frame, detection: Detection) -> FaceRegion | None:
        if detection.track_id is None or detection.track_id % 2:
            return None
        x1, y1, x2, y2 = detection.bbox_xyxy
        box = np.array([x1, y1, (x1 + x2) / 2, (y1 + y2) / 2])
        return FaceRegion(box, self.confidence)


def _face_settings(**kw: object) -> PetFaceSettings:
    return PetFaceSettings(model_name="fakeface@1", input_size=(32, 32), **kw)  # type: ignore[arg-type]


def test_face_without_provider_returns_none() -> None:
    backend = PoolBackend()
    emb = PetFaceEmbedder(backend, _face_settings())
    assert not emb.available
    out = emb.embed(_textured_frame(), [_det([0, 0, 200, 200], track_id=2)] * 3)
    assert out == [None, None, None]
    assert backend.batch_sizes == []


def test_face_with_provider() -> None:
    assert isinstance(FakeFaceProvider(), FaceRegionProvider)
    backend = PoolBackend()
    emb = PetFaceEmbedder(backend, _face_settings(), face_provider=FakeFaceProvider(0.8))
    dets = [
        _det([0, 0, 200, 200], track_id=2),
        _det([0, 0, 200, 200], track_id=3),  # provider finds no face
        _det([0, 0, 200, 200], cls="person", track_id=4),  # unsupported class
        _det([300, 100, 500, 300], track_id=6),
    ]
    out = emb.embed(_textured_frame(), dets)
    assert out[1] is None
    assert out[2] is None
    for e in (out[0], out[3]):
        assert e is not None
        assert e.modality is Modality.PET_FACE
        assert e.model == "fakeface@1"
        assert 0.0 < e.quality <= 0.8 + 1e-9
    assert backend.batch_sizes == [2]


def test_face_low_confidence_ignored() -> None:
    emb = PetFaceEmbedder(PoolBackend(), _face_settings(), face_provider=FakeFaceProvider(0.1))
    assert emb.embed(_textured_frame(), [_det([0, 0, 200, 200], track_id=2)]) == [None]


def test_keypoint_face_provider() -> None:
    frame = _textured_frame()
    kp = np.zeros((5, 3))
    kp[0] = (100, 100, 0.9)
    kp[1] = (140, 100, 0.9)
    kp[2] = (120, 130, 0.8)
    kp[3] = (400, 400, 0.1)  # not visible
    det = Detection(
        bbox_xyxy=np.array([50.0, 50.0, 300.0, 300.0]), cls="dog", score=0.9, keypoints=kp
    )
    provider = KeypointFaceRegionProvider([0, 1, 2, 3], min_visible=3, pad=0.25)
    region = provider.locate(frame, det)
    assert region is not None
    x1, y1, x2, y2 = region.bbox_xyxy
    assert x2 - x1 == pytest.approx(60.0)
    assert (x1 + x2) / 2 == pytest.approx(120.0)
    assert (y1 + y2) / 2 == pytest.approx(115.0)
    assert 0.8 <= region.confidence <= 0.9
    assert KeypointFaceRegionProvider([0, 3], min_visible=2).locate(frame, det) is None
    assert KeypointFaceRegionProvider([0, 9]).locate(frame, det) is None
    no_kp = _det([0, 0, 10, 10])
    assert provider.locate(frame, no_kp) is None
    with pytest.raises(ValueError):
        KeypointFaceRegionProvider([])
