"""Multimodal score fusion for dynamic identities.

Each modality (face, body, pet body, ...) yields gallery matches ``gid -> cosine``. The
fused score of a candidate is the weighted mean of its per-modality scores:

    fused(gid) = sum_m w_m * q_m * d_m(gid) * s_m(gid) / sum_m w_m * q_m * d_m(gid)

* ``w_m``: configured modality weight (``ResolverConfig.modality_weights``).
* ``q_m``: quality of this frame's embedding for modality ``m``.
* ``d_m(gid)``: time decay, only for short-lived evidence (``BODY``: clothes change from
  one day to the next): ``0.5 ** (age / body_half_life_s)`` where ``age`` is the time since
  the candidate was last seen.
* Modalities in which a candidate does not appear (not in the top-k, or no prototypes of
  that model) are left out of *its* mean rather than counted as zero, so an identity
  enrolled with body samples only can still be matched while a face is visible. The face
  weight dominates whenever both are present.

Scores are cosine similarities, mapped onto the resolver's decision scale by the model's
``ScoreCalibration`` when one is configured (``calibrate``), then clipped to [0, 1].
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from recognar.core.config import ScoreCalibration
from recognar.core.types import Embedding, GalleryMatch, Modality

DECAYING_MODALITIES: frozenset[Modality] = frozenset({Modality.BODY})


def calibrate(raw: float, cal: ScoreCalibration | None, accept: float, reject: float) -> float:
    """Map a raw cosine onto the decision scale: piecewise-linear through (0, 0),
    (cal.reject, reject), (cal.accept, accept), (1, 1); clipped to [0, 1]."""
    s = min(max(raw, 0.0), 1.0)
    if cal is None:
        return s
    xs = (0.0, cal.reject, cal.accept, 1.0)
    ys = (0.0, reject, accept, 1.0)
    for i in range(3):
        if s <= xs[i + 1]:
            return ys[i] + (s - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return 1.0


def find_calibration(
    model_name: str, table: Mapping[str, ScoreCalibration]
) -> ScoreCalibration | None:
    """Exact ``model_name`` first, then the longest key that is a prefix of it."""
    if model_name in table:
        return table[model_name]
    keys = [k for k in table if model_name.startswith(k)]
    return table[max(keys, key=len)] if keys else None


@dataclass(frozen=True, slots=True)
class ModalityEvidence:
    """One modality's embedding for one detection, and what the gallery returned."""

    embedding: Embedding
    matches: Sequence[GalleryMatch]

    @property
    def modality(self) -> Modality:
        return self.embedding.modality


@dataclass(frozen=True, slots=True)
class FusedScore:
    gid: str
    score: float
    evidence: dict[str, float] = field(default_factory=dict)
    """Per-modality cosine (clipped) that contributed, keyed by modality value."""


def fuse(
    evidence: Sequence[ModalityEvidence],
    weights: Mapping[Modality, float],
    *,
    age_s: Callable[[str], float | None] | None = None,
    body_half_life_s: float = 8 * 3600.0,
) -> dict[str, FusedScore]:
    """Fused score for every candidate that appears in at least one modality."""
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    parts: dict[str, dict[str, float]] = {}
    for ev in evidence:
        base = weights.get(ev.modality, 1.0) * max(ev.embedding.quality, 1e-3)
        for m in ev.matches:
            w = base
            if ev.modality in DECAYING_MODALITIES and age_s is not None:
                age = age_s(m.gid)
                if age is not None and age > 0:
                    w *= 0.5 ** (age / body_half_life_s)
            if w <= 0:
                continue
            s = min(max(m.score, 0.0), 1.0)
            num[m.gid] = num.get(m.gid, 0.0) + w * s
            den[m.gid] = den.get(m.gid, 0.0) + w
            parts.setdefault(m.gid, {})[ev.modality.value] = s
    return {gid: FusedScore(gid, num[gid] / den[gid], parts[gid]) for gid in num if den[gid] > 0}
