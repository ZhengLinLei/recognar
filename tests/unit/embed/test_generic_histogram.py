"""The weight-free colour-histogram backbone separates object instances (synthetic scenes)."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from recognar.core.types import Detection, Embedding, Frame
from recognar.embed.generic import (
    ColorHistogramBackbone,
    ColorHistogramSettings,
    GenericEmbedder,
    GenericEmbedderSettings,
    ObjectCrop,
)

Painter = Callable[[np.ndarray], None]


def _stripes(c1: tuple[int, int, int], c2: tuple[int, int, int], vertical: bool) -> Painter:
    def paint(img: np.ndarray) -> None:
        h, w = img.shape[:2]
        n = (w if vertical else h) / 8.0
        for i in range(8):
            a, b = round(i * n), round((i + 1) * n)
            col = c1 if i % 2 == 0 else c2
            if vertical:
                img[:, a:b] = col
            else:
                img[a:b, :] = col

    return paint


def _solid(c: tuple[int, int, int]) -> Painter:
    def paint(img: np.ndarray) -> None:
        img[:] = c

    return paint


def _checker(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> Painter:
    def paint(img: np.ndarray) -> None:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cell = (((yy * 6) // h + (xx * 6) // w) % 2).astype(bool)
        img[:] = c1
        img[cell] = c2

    return paint


def _two_tone(top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Painter:
    def paint(img: np.ndarray) -> None:
        h = img.shape[0]
        img[: h // 3] = top
        img[h // 3 :] = bottom

    return paint


RED, BLUE, GREEN = (40, 40, 200), (200, 60, 30), (50, 170, 60)
YELLOW, WHITE, BLACK = (40, 210, 230), (235, 235, 235), (25, 25, 25)

# Different instances, several deliberately close (same colours, different pattern / layout).
INSTANCES: dict[str, Painter] = {
    "red_blue_h": _stripes(RED, BLUE, vertical=False),
    "red_blue_v": _stripes(RED, BLUE, vertical=True),
    "green": _solid(GREEN),
    "yellow_black_check": _checker(YELLOW, BLACK),
    "white_top_red": _two_tone(WHITE, RED),
    "red_top_white": _two_tone(RED, WHITE),
    "blue_white_h": _stripes(BLUE, WHITE, vertical=False),
}

# (dx, dy, scale) views of the same instance: small shifts and scale changes.
VIEWS = [(0, 0, 1.0), (7, -5, 0.8), (-6, 9, 1.25), (11, 4, 0.9)]


def _scene(name: str, dx: int, dy: int, scale: float, seed: int) -> tuple[Frame, Detection]:
    rng = np.random.default_rng(seed)
    img = rng.integers(90, 160, size=(240, 320, 3), dtype=np.uint8)  # noisy grey clutter
    w, h = round(80 * scale), round(110 * scale)
    x1, y1 = 120 + dx, 60 + dy
    obj = np.zeros((h, w, 3), dtype=np.uint8)
    INSTANCES[name](obj)
    noise = rng.integers(-12, 13, size=obj.shape)
    img[y1 : y1 + h, x1 : x1 + w] = np.clip(obj.astype(int) + noise, 0, 255).astype(np.uint8)
    # Detector boxes are never pixel-perfect: jitter by up to 3 px.
    jitter = rng.integers(-3, 4, size=4)
    box = np.array([x1, y1, x1 + w, y1 + h], dtype=np.float64) + jitter
    det = Detection(bbox_xyxy=box, cls="suitcase", score=0.9)
    return Frame(image=img, timestamp=0.0), det


def _embed_all() -> dict[str, list[Embedding]]:
    embedder = GenericEmbedder()
    out: dict[str, list[Embedding]] = {}
    for k, name in enumerate(INSTANCES):
        embs: list[Embedding] = []
        for v, (dx, dy, scale) in enumerate(VIEWS):
            frame, det = _scene(name, dx, dy, scale, seed=100 * k + v)
            (emb,) = embedder.embed(frame, [det])
            assert emb is not None
            embs.append(emb)
        out[name] = embs
    return out


def test_same_instance_more_similar_than_different_instances() -> None:
    embs = _embed_all()
    same = [a.similarity(b) for views in embs.values() for a, b in itertools.combinations(views, 2)]
    diff = [
        a.similarity(b)
        for (_, va), (_, vb) in itertools.combinations(embs.items(), 2)
        for a in va
        for b in vb
    ]
    assert min(same) > max(diff), (min(same), max(diff))
    # A usable margin, not just a tie-break.
    assert min(same) - max(diff) > 0.05


def test_retrieval_is_perfect_on_synthetic_gallery() -> None:
    embs = _embed_all()
    gallery = [(name, views[0]) for name, views in embs.items()]
    for name, views in embs.items():
        for q in views[1:]:
            best = max(gallery, key=lambda g: q.similarity(g[1]))
            assert best[0] == name


def test_mask_removes_background_influence() -> None:
    obj = np.zeros((100, 60, 3), dtype=np.uint8)
    _solid(GREEN)(obj)
    mask = np.zeros((100, 60), dtype=bool)
    yy, xx = np.mgrid[0:100, 0:60]
    mask[((yy - 50) / 50.0) ** 2 + ((xx - 30) / 30.0) ** 2 <= 1.0] = True  # ellipse object
    crops = []
    for bg in (RED, BLUE):
        img = np.empty_like(obj)
        img[:] = bg
        img[mask] = obj[mask]
        crops.append(img)
    bb = ColorHistogramBackbone()
    masked = bb.extract([ObjectCrop(c, mask, 1.0) for c in crops])
    plain = bb.extract([ObjectCrop(c, None, 1.0) for c in crops])

    def cos(v: np.ndarray) -> float:
        return float(v[0] @ v[1] / np.linalg.norm(v[0]) / np.linalg.norm(v[1]))

    assert cos(masked) > 0.99
    assert cos(plain) < cos(masked) - 0.1


def test_name_and_dim_follow_settings() -> None:
    default = ColorHistogramBackbone()
    assert default.name == "hsvhist@1"
    s = ColorHistogramSettings()
    assert default.dim == (s.hue_bins * s.sat_bins + s.gray_bins + s.orient_bins) * 5
    other = ColorHistogramBackbone(ColorHistogramSettings(pyramid=(1,), orient_bins=0))
    assert other.name.startswith("hsvhist@1-")
    assert other.name != default.name
    crop = ObjectCrop(np.full((32, 32, 3), 128, dtype=np.uint8), None, 1.0)
    assert other.extract([crop]).shape == (1, other.dim)


def test_empty_mask_cells_give_zero_blocks_not_nan() -> None:
    img = np.full((40, 40, 3), 200, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=bool)
    mask[:20, :20] = True  # only the top-left quadrant is foreground
    feats = ColorHistogramBackbone().extract([ObjectCrop(img, mask, 1.0)])
    assert np.all(np.isfinite(feats))
    assert float(np.linalg.norm(feats)) > 0.0


@pytest.mark.parametrize("size", [(16, 16), (300, 40), (40, 300)])
def test_odd_aspect_ratios(size: tuple[int, int]) -> None:
    img = cv2.resize(np.arange(256, dtype=np.uint8).reshape(16, 16), size[::-1])
    crop = ObjectCrop(np.stack([img] * 3, axis=-1), None, 1.0)
    feats = ColorHistogramBackbone().extract([crop])
    assert feats.shape[0] == 1 and np.all(np.isfinite(feats))


def test_embedder_quality_is_reported() -> None:
    frame, det = _scene("green", 0, 0, 1.0, seed=1)
    embedder = GenericEmbedder(settings=GenericEmbedderSettings(good_crop_px=80))
    (emb,) = embedder.embed(frame, [det])
    assert emb is not None
    assert 0.0 < emb.quality <= 1.0
