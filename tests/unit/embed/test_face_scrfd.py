from __future__ import annotations

import numpy as np
import pytest

from recognar.embed.face import decode_scrfd, nms, scrfd_anchor_centers


def test_anchor_centers_layout() -> None:
    c = scrfd_anchor_centers(32, 64, 16, 2)
    assert c.shape == (2 * 4 * 2, 2)
    np.testing.assert_array_equal(c[0], [0, 0])
    np.testing.assert_array_equal(c[1], [0, 0])  # 2 anchors per cell
    np.testing.assert_array_equal(c[2], [16, 0])  # x varies fastest
    np.testing.assert_array_equal(c[8], [0, 16])


def test_nms() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.8, 0.9, 0.7])
    assert nms(boxes, scores, 0.4) == [1, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.4) == []


def _outputs(h: int, w: int) -> list[np.ndarray]:
    """Synthetic 9-output SCRFD result with a single face on stride 16."""
    strides = (8, 16, 32)
    scores, bboxes, kpss = [], [], []
    for s in strides:
        n = len(scrfd_anchor_centers(h, w, s, 2))
        scores.append(np.zeros((n, 1), np.float32))
        bboxes.append(np.zeros((n, 4), np.float32))
        kpss.append(np.zeros((n, 10), np.float32))
    centers = scrfd_anchor_centers(h, w, 16, 2)
    idx = int(np.nonzero((centers[:, 0] == 64) & (centers[:, 1] == 48))[0][0])
    scores[1][idx] = 0.95
    bboxes[1][idx] = [1.0, 1.5, 2.0, 2.5]  # stride units
    kpss[1][idx] = np.arange(10, dtype=np.float32) / 10.0
    return [*scores, *bboxes, *kpss]


def test_decode_scrfd_single_face() -> None:
    faces = decode_scrfd(_outputs(96, 128), 96, 128, score_threshold=0.5)
    assert len(faces) == 1
    f = faces[0]
    assert f.score == pytest.approx(0.95)
    np.testing.assert_allclose(f.bbox, [64 - 16, 48 - 24, 64 + 32, 48 + 40])
    expected_kps = np.array([64.0, 48.0]) + (np.arange(10) / 10.0 * 16).reshape(5, 2)
    np.testing.assert_allclose(f.landmarks, expected_kps, atol=1e-5)


def test_decode_scrfd_threshold_and_bad_layouts() -> None:
    assert decode_scrfd(_outputs(96, 128), 96, 128, score_threshold=0.99) == []
    with pytest.raises(ValueError):
        decode_scrfd(_outputs(96, 128)[:6], 96, 128)  # no keypoint heads
    with pytest.raises(ValueError):
        decode_scrfd(_outputs(96, 128), 64, 64)  # wrong input size for these outputs
