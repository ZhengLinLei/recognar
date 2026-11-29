"""Face models with real weights: load check, LFW verification, latency.

Skipped unless the files exist. Paths (override with environment variables):

* ``RECOGNAR_FACE_DET``  (default ``weights/det_10g.onnx``)   - SCRFD-10G with keypoints
* ``RECOGNAR_FACE_REC``  (default ``weights/w600k_r50.onnx``) - ArcFace R50 (WebFace600K)
* ``RECOGNAR_FACE_PRESET`` (default ``arcface``; ``sface`` for OpenCV Zoo SFace)
* ``RECOGNAR_LFW_DIR``   (default ``data/lfw``) containing ``<name>/<name>_0001.jpg`` and
  ``pairs.txt`` (the standard 6000-pair, 10-fold view 2 protocol).

Run: ``pytest -m integration tests/unit/embed/test_face_weights_integration.py``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
DET = Path(os.environ.get("RECOGNAR_FACE_DET", ROOT / "weights/det_10g.onnx"))
REC = Path(os.environ.get("RECOGNAR_FACE_REC", ROOT / "weights/w600k_r50.onnx"))
PRESET = os.environ.get("RECOGNAR_FACE_PRESET", "arcface")
LFW = Path(os.environ.get("RECOGNAR_LFW_DIR", ROOT / "data/lfw"))

needs_weights = pytest.mark.skipif(
    not (DET.is_file() and REC.is_file()), reason=f"missing {DET} or {REC}"
)


def _embedder(device: str = "cpu"):  # type: ignore[no-untyped-def]
    from recognar.embed.face import (  # noqa: PLC0415
        FaceEmbedder,
        FaceEmbedderSettings,
        OnnxFaceRecognizer,
        ScrfdDetector,
    )

    return FaceEmbedder(
        ScrfdDetector(DET, device, input_size=(640, 640)),
        OnnxFaceRecognizer(REC, device, PRESET),  # type: ignore[arg-type]
        FaceEmbedderSettings(min_quality=0.0, min_face_px=8.0, flip_augment=True),
    )


@pytest.mark.integration
@needs_weights
def test_verify_face_models() -> None:
    from recognar.embed.face import verify_face_models  # noqa: PLC0415

    info = verify_face_models(DET, REC, "cpu", PRESET)  # type: ignore[arg-type]
    assert info["embedding_dim"] in (128, 512)
    assert info["faces_on_blank_image"] == 0


def _read_pairs(path: Path) -> list[tuple[str, int, str, int, bool]]:
    pairs = []
    for line in path.read_text().splitlines()[1:]:
        p = line.split()
        if len(p) == 3:
            pairs.append((p[0], int(p[1]), p[0], int(p[2]), True))
        elif len(p) == 4:
            pairs.append((p[0], int(p[1]), p[2], int(p[3]), False))
    return pairs


def lfw_accuracy(sims: np.ndarray, same: np.ndarray, folds: int = 10) -> float:
    """Standard 10-fold accuracy: threshold picked on 9 folds, measured on the 10th."""
    idx = np.array_split(np.arange(len(sims)), folds)
    thresholds = np.linspace(-1, 1, 401)
    accs = []
    for k in range(folds):
        test = idx[k]
        train = np.concatenate([idx[j] for j in range(folds) if j != k])
        best = max(thresholds, key=lambda t: np.mean((sims[train] >= t) == same[train]))
        accs.append(np.mean((sims[test] >= best) == same[test]))
    return float(np.mean(accs))


def test_lfw_accuracy_helper() -> None:
    sims = np.array([0.9, 0.8, 0.1, 0.0] * 10)
    same = np.array([True, True, False, False] * 10)
    assert lfw_accuracy(sims, same) == 1.0


@pytest.mark.integration
@needs_weights
@pytest.mark.skipif(not (LFW / "pairs.txt").is_file(), reason=f"missing {LFW}/pairs.txt")
def test_lfw_verification_accuracy() -> None:
    import cv2  # noqa: PLC0415

    emb = _embedder()
    cache: dict[tuple[str, int], np.ndarray | None] = {}

    def vec(name: str, n: int) -> np.ndarray | None:
        if (name, n) not in cache:
            img = cv2.imread(str(LFW / name / f"{name}_{n:04d}.jpg"))
            e = None if img is None else emb.embed_image(img)
            cache[(name, n)] = None if e is None else e.vector
        return cache[(name, n)]

    pairs = _read_pairs(LFW / "pairs.txt")
    sims, same = [], []
    for a, i, b, j, s in pairs:
        va, vb = vec(a, i), vec(b, j)
        sims.append(-1.0 if va is None or vb is None else float(va @ vb))  # miss = error
        same.append(s)
    acc = lfw_accuracy(np.array(sims), np.array(same))
    print(f"LFW 10-fold accuracy: {acc:.4f} on {len(pairs)} pairs")
    assert acc >= 0.99


@pytest.mark.integration
@needs_weights
@pytest.mark.gpu
def test_face_latency_per_person_gpu() -> None:
    import onnxruntime as ort  # noqa: PLC0415

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA provider not available")
    from recognar.embed.face import OnnxFaceRecognizer, ScrfdDetector  # noqa: PLC0415

    det = ScrfdDetector(DET, "cuda", input_size=(160, 160))
    rec = OnnxFaceRecognizer(REC, "cuda", PRESET)  # type: ignore[arg-type]
    rng = np.random.default_rng(0)
    heads = [rng.integers(0, 256, (120, 120, 3), dtype=np.uint8) for _ in range(8)]
    faces = [rng.integers(0, 256, (112, 112, 3), dtype=np.uint8) for _ in range(8)]
    for _ in range(5):  # warm-up
        det.detect(heads)
        rec.embed(faces)
    t0 = time.perf_counter()
    reps = 20
    for _ in range(reps):
        det.detect(heads)
        rec.embed(faces)
    ms = (time.perf_counter() - t0) / reps / len(faces) * 1000
    print(f"face detect+recognise: {ms:.2f} ms/person")
    assert ms <= 15.0
