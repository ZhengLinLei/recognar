from __future__ import annotations

import pytest

from recognar.core.types import Embedding, GalleryMatch, Modality
from recognar.resolver.fusion import ModalityEvidence, fuse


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
