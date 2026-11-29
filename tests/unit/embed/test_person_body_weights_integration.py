"""Body ReID with real weights: load check, Market-1501 Rank-1, latency.

Skipped unless the files exist. Paths (override with environment variables):

* ``RECOGNAR_BODY_REID`` (default ``weights/osnet_x1_0_market1501.onnx``)
* ``RECOGNAR_MARKET_DIR`` (default ``data/Market-1501-v15.09.15``) with ``query/`` and
  ``bounding_box_test/``.

Run: ``pytest -m integration tests/unit/embed/test_person_body_weights_integration.py``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
REID = Path(os.environ.get("RECOGNAR_BODY_REID", ROOT / "weights/osnet_x1_0_market1501.onnx"))
MARKET = Path(os.environ.get("RECOGNAR_MARKET_DIR", ROOT / "data/Market-1501-v15.09.15"))

needs_weights = pytest.mark.skipif(not REID.is_file(), reason=f"missing {REID}")


def parse_market_name(name: str) -> tuple[int, int]:
    """``0001_c1s1_001051_00.jpg`` -> (pid, camid). Junk images have pid -1."""
    pid_s, rest = name.split("_", 1)
    return int(pid_s), int(rest[1])


def rank1(
    q_feats: np.ndarray,
    q_ids: np.ndarray,
    q_cams: np.ndarray,
    g_feats: np.ndarray,
    g_ids: np.ndarray,
    g_cams: np.ndarray,
) -> float:
    """Market-1501 protocol: gallery images with the same pid *and* camera as the query
    (and junk, pid -1) are ignored."""
    hits = []
    for i in range(len(q_feats)):
        sims = g_feats @ q_feats[i]
        valid = ~(((g_ids == q_ids[i]) & (g_cams == q_cams[i])) | (g_ids == -1))
        if not np.any(valid & (g_ids == q_ids[i])):
            continue
        best = np.flatnonzero(valid)[np.argmax(sims[valid])]
        hits.append(g_ids[best] == q_ids[i])
    return float(np.mean(hits))


def test_market_helpers() -> None:
    assert parse_market_name("0001_c1s1_001051_00.jpg") == (1, 1)
    assert parse_market_name("-1_c3s2_000000_00.jpg") == (-1, 3)
    q = np.eye(2, dtype=np.float32)
    g = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    # Query 0 (pid 5, cam 1): gallery 0 is same pid+cam (ignored), gallery 1 matches.
    r = rank1(q, np.array([5, 6]), np.array([1, 1]), g, np.array([5, 5, 6]), np.array([1, 2, 2]))
    assert r == 1.0


@pytest.mark.integration
@needs_weights
def test_verify_body_model() -> None:
    from recognar.embed.person_body import verify_body_model  # noqa: PLC0415

    info = verify_body_model(REID, "cpu")
    assert info["embedding_dim"] >= 256


def _features(paths: list[Path], device: str | None) -> np.ndarray:
    import cv2  # noqa: PLC0415

    from recognar.embed.person_body import (  # noqa: PLC0415
        OnnxReidBackend,
        PersonBodyEmbedder,
        PersonBodySettings,
    )

    emb = PersonBodyEmbedder(OnnxReidBackend(REID, device), PersonBodySettings(flip_augment=True))
    out = []
    for start in range(0, len(paths), 64):
        crops = [cv2.imread(str(p)) for p in paths[start : start + 64]]
        out.append(emb.embed_crops(crops))
    return np.concatenate(out)


@pytest.mark.integration
@needs_weights
@pytest.mark.skipif(not (MARKET / "query").is_dir(), reason=f"missing {MARKET}")
def test_market1501_rank1() -> None:
    qp = sorted((MARKET / "query").glob("*.jpg"))
    gp = sorted((MARKET / "bounding_box_test").glob("*.jpg"))
    q_meta = np.array([parse_market_name(p.name) for p in qp])
    g_meta = np.array([parse_market_name(p.name) for p in gp])
    r1 = rank1(
        _features(qp, None),
        q_meta[:, 0],
        q_meta[:, 1],
        _features(gp, None),
        g_meta[:, 0],
        g_meta[:, 1],
    )
    print(f"Market-1501 Rank-1: {r1:.4f} ({len(qp)} queries, {len(gp)} gallery)")
    assert r1 >= 0.90


@pytest.mark.integration
@needs_weights
@pytest.mark.gpu
def test_body_latency_per_person_gpu() -> None:
    import onnxruntime as ort  # noqa: PLC0415

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA provider not available")
    from recognar.embed.person_body import OnnxReidBackend  # noqa: PLC0415

    backend = OnnxReidBackend(REID, "cuda")
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 256, (300, 120, 3), dtype=np.uint8) for _ in range(8)]
    for _ in range(5):
        backend.embed(crops)
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        backend.embed(crops)
    ms = (time.perf_counter() - t0) / reps / len(crops) * 1000
    print(f"body ReID: {ms:.2f} ms/person")
    assert ms <= 15.0
