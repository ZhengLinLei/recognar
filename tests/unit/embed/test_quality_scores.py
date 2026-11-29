from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from recognar.embed import quality as q
from recognar.embed._crops import ARCFACE_TEMPLATE_112


def _textured(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_ramp_endpoints_and_monotonic() -> None:
    assert q.ramp(0.0, 1.0, 2.0) == 0.0
    assert q.ramp(1.0, 1.0, 2.0) == 0.0
    assert q.ramp(2.0, 1.0, 2.0) == 1.0
    assert q.ramp(1.5, 1.0, 2.0) == pytest.approx(0.5)
    vals = [q.ramp(x, 0.0, 1.0) for x in np.linspace(-1, 2, 50)]
    assert all(b >= a for a, b in itertools.pairwise(vals))
    with pytest.raises(ValueError):
        q.ramp(0.5, 1.0, 1.0)


def test_combine_is_geometric_mean_and_zero_dominates() -> None:
    assert q.combine([1.0, 1.0]) == pytest.approx(1.0)
    assert q.combine([0.25, 1.0]) == pytest.approx(0.5)
    assert q.combine([0.9, 0.0, 1.0]) == 0.0
    assert q.combine([]) == 0.0
    assert q.combine([1.5]) == 1.0  # clipped


def test_laplacian_variance_matches_cv2_and_detects_blur() -> None:
    cv2 = pytest.importorskip("cv2")
    img = _textured(64, 48)
    gray = q.to_gray(img)
    ref = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)[1:-1, 1:-1].var()
    assert q.laplacian_variance(img) == pytest.approx(ref, rel=1e-9)
    blurred = cv2.GaussianBlur(img, (9, 9), 3)
    assert q.laplacian_variance(blurred) < 0.1 * q.laplacian_variance(img)
    flat = np.full((32, 32, 3), 128, dtype=np.uint8)
    assert q.laplacian_variance(flat) == 0.0
    assert q.laplacian_variance(np.zeros((2, 2, 3), dtype=np.uint8)) == 0.0


def test_aspect_score() -> None:
    assert q.aspect_score(40, 100, 2.5, 0.45) == pytest.approx(1.0)
    assert q.aspect_score(80, 100, 2.5, 0.45) < 0.4  # sitting / partial person
    assert q.aspect_score(0, 100, 2.5, 0.45) == 0.0
    # symmetric in log space: h/w = 5 and h/w = 1.25 are both a factor 2 off
    assert q.aspect_score(20, 100, 2.5, 0.45) == pytest.approx(q.aspect_score(80, 100, 2.5, 0.45))


def test_truncation_score() -> None:
    inside = np.array([10.0, 10.0, 50.0, 100.0])
    assert q.truncation_score(inside, 200, 200) == 1.0
    top_cut = np.array([10.0, 0.0, 50.0, 100.0])
    assert q.truncation_score(top_cut, 200, 200) == pytest.approx(0.7)
    corner = np.array([0.0, 0.0, 200.0, 200.0])
    assert q.truncation_score(corner, 200, 200) == pytest.approx(0.7 * 0.7 * 0.8 * 0.8)


def test_frontal_template_is_frontal() -> None:
    yaw, pitch = q.face_pose_ratios(ARCFACE_TEMPLATE_112)
    assert abs(yaw) < 0.02
    assert abs(pitch) < 1e-9
    assert q.frontal_score(ARCFACE_TEMPLATE_112) > 0.99


def test_frontal_invariant_to_roll_scale_translation() -> None:
    a = math.radians(35)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    moved = (ARCFACE_TEMPLATE_112 * 2.7) @ R.T + np.array([300.0, -40.0])
    assert q.frontal_score(moved) == pytest.approx(q.frontal_score(ARCFACE_TEMPLATE_112))


def test_frontal_penalises_yaw_and_pitch() -> None:
    iod = float(np.linalg.norm(ARCFACE_TEMPLATE_112[1] - ARCFACE_TEMPLATE_112[0]))
    base_yaw = q.face_pose_ratios(ARCFACE_TEMPLATE_112)[0]
    yawed = ARCFACE_TEMPLATE_112.copy()
    yawed[2, 0] += 0.4 * iod
    assert q.face_pose_ratios(yawed)[0] == pytest.approx(base_yaw + 0.4, abs=0.01)
    assert 0.0 < q.frontal_score(yawed) < 0.6
    profile = ARCFACE_TEMPLATE_112.copy()
    profile[2, 0] += 0.8 * iod
    assert q.frontal_score(profile) == 0.0
    down = ARCFACE_TEMPLATE_112.copy()
    down[2, 1] += 15.0
    assert q.frontal_score(down) < 0.5
    assert q.frontal_score(np.zeros((5, 2))) == 0.0


def test_face_quality_orders_samples() -> None:
    sharp = _textured(112, 112)
    good = q.face_quality(sharp, 100.0, ARCFACE_TEMPLATE_112, 0.9)
    small = q.face_quality(sharp, 30.0, ARCFACE_TEMPLATE_112, 0.9)
    flat = q.face_quality(np.full((112, 112, 3), 90, np.uint8), 100.0, ARCFACE_TEMPLATE_112, 0.9)
    assert good > 0.9
    assert 0.0 < small < good
    assert flat == 0.0
    no_det = q.FaceQualitySettings(use_detector_score=False)
    assert q.face_quality(sharp, 100.0, ARCFACE_TEMPLATE_112, 0.1, no_det) == pytest.approx(1.0)


def test_body_quality() -> None:
    img = _textured(480, 640)
    standing = np.array([100.0, 50.0, 180.0, 250.0])  # h/w = 2.5, fully inside
    assert q.body_quality(img, standing) > 0.95
    tiny = np.array([100.0, 50.0, 110.0, 75.0])
    assert q.body_quality(img, tiny) == 0.0
    cut = np.array([0.0, 0.0, 80.0, 200.0])
    assert 0.0 < q.body_quality(img, cut) < q.body_quality(img, standing)
    assert q.body_quality(np.zeros_like(img), standing) == 0.0
    assert q.body_quality(img, np.array([700.0, 10.0, 720.0, 100.0])) == 0.0  # outside


def test_settings_validation() -> None:
    with pytest.raises(ValueError):
        q.FaceQualitySettings(min_size_px=80, good_size_px=40)
    with pytest.raises(ValueError):
        q.BodyQualitySettings(blur_low=50, blur_high=10)
    with pytest.raises(ValueError):
        q.BodyQualitySettings(unknown=1)  # type: ignore[call-arg]
