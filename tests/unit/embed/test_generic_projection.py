"""PCA whitening projection hook."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from recognar.core.types import Detection, Frame
from recognar.embed.generic import (
    EmbeddingProjection,
    F32Array,
    GenericEmbedder,
    ObjectCrop,
    PCAWhitening,
)


def _data(n: int = 200, d: int = 16, seed: int = 0) -> F32Array:
    rng = np.random.default_rng(seed)
    scales = np.linspace(5.0, 0.5, d)
    return (rng.standard_normal((n, d)) * scales + 3.0).astype(np.float32)


def test_whitening_decorrelates_and_normalises() -> None:
    x = _data()
    pw = PCAWhitening.fit(x, out_dim=8, shrinkage=0.0)
    assert isinstance(pw, EmbeddingProjection)
    y = pw.apply(x, ["obj"] * len(x))
    assert y.shape == (len(x), 8) and y.dtype == np.float32
    np.testing.assert_allclose(y.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(np.cov(y.T), np.eye(8), atol=1e-2)
    assert pw.name.startswith("pcaw8-")


def test_per_class_transforms_and_fallback() -> None:
    a, b = _data(seed=1), _data(seed=2) * 2.0
    classes = ["cart"] * len(a) + ["bag"] * len(b) + ["rare"] * 5
    x = np.concatenate([a, b, _data(n=5, seed=3)])
    pw = PCAWhitening.fit(x, classes, out_dim=4, min_class_samples=32)
    assert pw.classes == ("bag", "cart")
    global_only = PCAWhitening.fit(x, out_dim=4)
    # "rare" and unknown classes use the global transform.
    np.testing.assert_allclose(
        pw.apply(x[:3], ["rare", "unknown", "rare"]),
        global_only.apply(x[:3], ["x"] * 3),
        atol=1e-5,
    )
    assert not np.allclose(pw.apply(x[:3], ["cart"] * 3), global_only.apply(x[:3], ["x"] * 3))


def test_save_load_roundtrip(tmp_path: Path) -> None:
    x = _data()
    pw = PCAWhitening.fit(x, ["c"] * len(x), out_dim=6, min_class_samples=10)
    path = tmp_path / "w.npz"
    pw.save(path)
    loaded = PCAWhitening.load(path)
    assert loaded.name == pw.name
    np.testing.assert_allclose(loaded.apply(x, ["c"] * len(x)), pw.apply(x, ["c"] * len(x)))
    assert PCAWhitening.fit(_data(seed=9), out_dim=6).name != pw.name


def test_fit_validation() -> None:
    with pytest.raises(ValueError):
        PCAWhitening.fit(np.zeros((1, 4)))
    with pytest.raises(ValueError):
        PCAWhitening.fit(_data(), out_dim=99)
    with pytest.raises(ValueError):
        PCAWhitening.fit(_data(), classes=["a"])
    pw = PCAWhitening.fit(_data(), out_dim=4)
    with pytest.raises(ValueError):
        pw.apply(np.zeros((2, 3), dtype=np.float32), ["a", "a"])


class _MeanColour:
    @property
    def name(self) -> str:
        return "meancolour@1"

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        return np.asarray([c.image.reshape(-1, 3).mean(axis=0) for c in crops], dtype=np.float32)


def test_embedder_with_projection() -> None:
    rng = np.random.default_rng(0)
    frame = Frame(image=rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), timestamp=0.0)
    dets = [
        Detection(np.array([0.0, 0.0, 60.0, 60.0]), "cart", 0.9),
        Detection(np.array([50.0, 40.0, 150.0, 110.0]), "cart", 0.9),
    ]
    base = GenericEmbedder(_MeanColour())
    idx, feats = base.extract_features(frame, dets)
    assert idx == [0, 1] and feats.shape == (2, 3)
    pw = PCAWhitening.fit(rng.standard_normal((50, 3)) * 20 + 120, out_dim=3)
    projected = GenericEmbedder(_MeanColour(), projection=pw)
    assert projected.model_name == f"meancolour@1+{pw.name}"
    out = projected.embed(frame, dets)
    assert all(e is not None and e.model == projected.model_name for e in out)
