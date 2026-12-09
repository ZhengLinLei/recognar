from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from pydantic import ValidationError

from recognar.core.config import ScoreCalibration
from recognar.core.types import Embedding, GalleryMatch, Modality
from recognar.resolver.fusion import ModalityEvidence, calibrate, find_calibration, fuse


def ev(modality: Modality, quality: float, **scores: float) -> ModalityEvidence:
    emb = Embedding.from_raw([1.0, 0.0], f"m-{modality.value}", modality, quality)
    return ModalityEvidence(emb, [GalleryMatch(g, s, modality) for g, s in scores.items()])


WEIGHTS = {Modality.FACE: 1.0, Modality.BODY: 0.5}


def test_weighted_mean_over_modalities() -> None:
    out = fuse([ev(Modality.FACE, 1.0, a=0.9), ev(Modality.BODY, 1.0, a=0.3)], WEIGHTS)
    assert out["a"].score == pytest.approx((0.9 + 0.5 * 0.3) / 1.5)
    assert out["a"].evidence == {"face": 0.9, "body": 0.3}


def test_missing_modality_is_neutral_and_scores_are_clipped() -> None:
    out = fuse([ev(Modality.FACE, 1.0, a=0.8), ev(Modality.BODY, 1.0, b=-0.2)], WEIGHTS)
    assert out["a"].score == pytest.approx(0.8)
    assert out["b"].score == 0.0


def test_quality_weights_evidence() -> None:
    out = fuse([ev(Modality.FACE, 0.1, a=0.2), ev(Modality.BODY, 1.0, a=0.8)], WEIGHTS)
    assert out["a"].score == pytest.approx((0.1 * 0.2 + 0.5 * 0.8) / 0.6)


def test_body_evidence_decays_with_age() -> None:
    evidence = [ev(Modality.FACE, 1.0, a=0.5), ev(Modality.BODY, 1.0, a=1.0)]
    fresh = fuse(evidence, WEIGHTS, age_s=lambda g: 0.0, body_half_life_s=100.0)["a"].score
    old = fuse(evidence, WEIGHTS, age_s=lambda g: 1000.0, body_half_life_s=100.0)["a"].score
    assert fresh == pytest.approx(2 / 3)
    assert old < 0.51  # clothes from long ago barely count; the face decides


def test_calibration_maps_anchors_onto_thresholds() -> None:
    cal = ScoreCalibration(accept=0.4, reject=0.2)
    assert calibrate(0.4, cal, accept=0.6, reject=0.4) == pytest.approx(0.6)
    assert calibrate(0.2, cal, accept=0.6, reject=0.4) == pytest.approx(0.4)
    assert calibrate(0.1, cal, accept=0.6, reject=0.4) == pytest.approx(0.2)
    assert calibrate(0.7, cal, accept=0.6, reject=0.4) == pytest.approx(0.8)
    assert calibrate(-0.3, cal, accept=0.6, reject=0.4) == 0.0
    assert calibrate(1.0, cal, accept=0.6, reject=0.4) == pytest.approx(1.0)
    assert calibrate(0.5, None, accept=0.6, reject=0.4) == 0.5
    xs = np.linspace(-1, 1, 101)
    ys = [calibrate(float(x), cal, 0.6, 0.4) for x in xs]
    assert all(b >= a for a, b in pairwise(ys))


def test_calibration_lookup_and_validation() -> None:
    a, b = ScoreCalibration(accept=0.4, reject=0.2), ScoreCalibration(accept=0.7, reject=0.3)
    table = {"sface": a, "sface_v2": b, "dino@224": b}
    assert find_calibration("sface_2021@abc", table) is a
    assert find_calibration("sface_v2@x", table) is b  # longest prefix wins
    assert find_calibration("dino@224", table) is b
    assert find_calibration("osnet", table) is None
    with pytest.raises(ValidationError):
        ScoreCalibration(accept=0.2, reject=0.4)
