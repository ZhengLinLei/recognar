from __future__ import annotations

import math

import numpy as np
import pytest

from recognar.embed._crops import (
    ARCFACE_TEMPLATE_112,
    align_face,
    apply_affine,
    estimate_similarity,
)


def _similarity(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
        ]
    )


def _invert(M: np.ndarray) -> np.ndarray:
    A = np.vstack([M, [0.0, 0.0, 1.0]])
    return np.linalg.inv(A)[:2]


def test_identity_on_template() -> None:
    M = estimate_similarity(ARCFACE_TEMPLATE_112, ARCFACE_TEMPLATE_112)
    np.testing.assert_allclose(M, [[1, 0, 0], [0, 1, 0]], atol=1e-9)


@pytest.mark.parametrize(
    ("scale", "angle", "tx", "ty"),
    [(1.0, 0.0, 10.0, -5.0), (0.5, 30.0, 200.0, 100.0), (3.2, -75.0, -20.0, 400.0)],
)
def test_recovers_known_similarity(scale: float, angle: float, tx: float, ty: float) -> None:
    # Landmarks in the frame are the template pushed through the inverse of the expected
    # frame->template transform; estimation must return that transform exactly.
    expected = _similarity(scale, angle, tx, ty)
    frame_pts = apply_affine(_invert(expected), ARCFACE_TEMPLATE_112)
    M = estimate_similarity(frame_pts, ARCFACE_TEMPLATE_112)
    np.testing.assert_allclose(M, expected, atol=1e-8)
    np.testing.assert_allclose(apply_affine(M, frame_pts), ARCFACE_TEMPLATE_112, atol=1e-8)


def test_known_landmarks_give_expected_matrix() -> None:
    # A face twice the template size, translated by (100, 50), no rotation:
    # frame->template is x/2 - 50, y/2 - 25.
    frame_pts = ARCFACE_TEMPLATE_112 * 2.0 + np.array([100.0, 50.0])
    M = estimate_similarity(frame_pts, ARCFACE_TEMPLATE_112)
    np.testing.assert_allclose(M, [[0.5, 0.0, -50.0], [0.0, 0.5, -25.0]], atol=1e-9)


def test_least_squares_with_noise_and_no_reflection() -> None:
    rng = np.random.default_rng(1)
    expected = _similarity(0.8, 12.0, 5.0, 7.0)
    frame_pts = apply_affine(_invert(expected), ARCFACE_TEMPLATE_112)
    noisy = frame_pts + rng.normal(0, 0.5, frame_pts.shape)
    M = estimate_similarity(noisy, ARCFACE_TEMPLATE_112)
    np.testing.assert_allclose(M, expected, atol=0.1 * np.abs(expected).max())
    assert np.linalg.det(M[:, :2]) > 0
    # Mirrored landmarks must not produce a reflection.
    mirrored = ARCFACE_TEMPLATE_112 * np.array([-1.0, 1.0])
    assert np.linalg.det(estimate_similarity(mirrored, ARCFACE_TEMPLATE_112)[:, :2]) > 0


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        estimate_similarity(np.zeros((5, 2)), ARCFACE_TEMPLATE_112)
    with pytest.raises(ValueError):
        estimate_similarity(np.zeros((4, 2)), ARCFACE_TEMPLATE_112)


def test_align_face_warps_landmarks_onto_template() -> None:
    pytest.importorskip("cv2")
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    expected = _similarity(0.6, 20.0, -40.0, -30.0)
    frame_pts = apply_affine(_invert(expected), ARCFACE_TEMPLATE_112)
    # Paint a bright dot at the frame position of the nose tip.
    nx, ny = np.round(frame_pts[2]).astype(int)
    image[ny - 2 : ny + 3, nx - 2 : nx + 3] = 255
    aligned, M = align_face(image, frame_pts)
    assert aligned.shape == (112, 112, 3)
    np.testing.assert_allclose(M, expected, atol=1e-8)
    ys, xs = np.nonzero(aligned[..., 0] > 100)
    assert abs(xs.mean() - ARCFACE_TEMPLATE_112[2, 0]) < 1.5
    assert abs(ys.mean() - ARCFACE_TEMPLATE_112[2, 1]) < 1.5
