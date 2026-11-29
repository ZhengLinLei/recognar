"""Re-identification metrics from embeddings and labels (vectorised numpy).

Closed set (every query identity is in the gallery):
    * **CMC** Rank-k: fraction of valid queries whose first correct gallery match is within
      the top ``k`` by similarity.
    * **mAP**: mean over valid queries of average precision, ``AP = mean(precision@hit)``
      over the ranks where a correct gallery item appears (torchreid / fast-reid convention).

Market-1501 protocol (``query_cams`` / ``gallery_cams`` given): for each query, gallery
samples with the *same identity and the same camera* are ignored, and gallery samples with
label ``JUNK_LABEL`` (-1) are always ignored. Queries left without any correct gallery
match are skipped (reported as ``num_skipped``).

Open set:
    * **Verification** (pairs, 1:1): genuine scores = same-identity pairs, impostor scores =
      different-identity pairs. ``FAR(t) = P(impostor >= t)``, ``FRR(t) = P(genuine < t)``,
      ``TAR(t) = 1 - FRR(t)``.
    * **Identification** (1:N watch list, ISO/IEC 19795-1 / NIST FRVT): probes are *mated*
      (identity enrolled in the gallery) or *non-mated*. Per identity the gallery score is the
      best sample (like ``Gallery.query``). ``DIR(t) = P(mated probe ranks its identity first
      AND score >= t)``; ``FPIR(t) = P(non-mated probe's top score >= t)`` - called FAR here.

Scores are cosine similarities of L2-normalised embeddings (higher = more similar).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

JUNK_LABEL = -1


def _as_matrix(x: npt.ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (N, D) array, got shape {arr.shape}")
    return arr


def l2_normalize(x: npt.ArrayLike) -> FloatArray:
    arr = _as_matrix(x, "embeddings")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def similarity_matrix(query: npt.ArrayLike, gallery: npt.ArrayLike) -> FloatArray:
    """Cosine similarity ``(Q, G)``; inputs are re-normalised defensively."""
    q = l2_normalize(query)
    g = l2_normalize(gallery)
    if q.shape[1] != g.shape[1]:
        raise ValueError(f"dimension mismatch: {q.shape[1]} vs {g.shape[1]}")
    return q @ g.T


# --- closed set -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClosedSetResult:
    cmc: dict[int, float]
    """Rank-k -> accuracy."""

    mAP: float
    num_queries: int
    """Valid queries (with at least one correct gallery match)."""

    num_skipped: int

    def as_dict(self) -> dict[str, float | int]:
        out: dict[str, float | int] = {f"rank{k}": v for k, v in sorted(self.cmc.items())}
        out["mAP"] = self.mAP
        out["num_queries"] = self.num_queries
        out["num_skipped"] = self.num_skipped
        return out


def evaluate_closed_set_scores(
    scores: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    gallery_labels: npt.ArrayLike,
    query_cams: npt.ArrayLike | None = None,
    gallery_cams: npt.ArrayLike | None = None,
    ranks: Sequence[int] = (1, 5, 10),
) -> ClosedSetResult:
    """CMC and mAP from a precomputed ``(Q, G)`` similarity matrix."""
    s = _as_matrix(scores, "scores")
    ql = np.asarray(query_labels)
    gl = np.asarray(gallery_labels)
    if s.shape != (len(ql), len(gl)):
        raise ValueError(f"scores shape {s.shape} does not match labels ({len(ql)}, {len(gl)})")
    if (query_cams is None) != (gallery_cams is None):
        raise ValueError("give both query_cams and gallery_cams, or neither")

    order = np.argsort(-s, axis=1, kind="stable")
    sorted_labels = gl[order]
    matches = sorted_labels == ql[:, None]
    ignore = sorted_labels == JUNK_LABEL
    if query_cams is not None and gallery_cams is not None:
        qc = np.asarray(query_cams)
        gc = np.asarray(gallery_cams)
        ignore |= matches & (gc[order] == qc[:, None])
    keep = ~ignore

    max_rank = max(ranks) if ranks else 1
    cmc_hits = np.zeros(max_rank)
    aps: list[float] = []
    skipped = 0
    for i in range(len(ql)):
        m = matches[i][keep[i]]
        if not m.any():
            skipped += 1
            continue
        hits = np.flatnonzero(m)  # 0-based ranks of the correct matches
        first = int(hits[0])
        if first < max_rank:
            cmc_hits[first:] += 1
        precision_at_hits = np.arange(1, len(hits) + 1) / (hits + 1)
        aps.append(float(precision_at_hits.mean()))

    n = len(aps)
    cmc = {int(k): float(cmc_hits[k - 1] / n) if n else 0.0 for k in ranks}
    return ClosedSetResult(
        cmc=cmc,
        mAP=float(np.mean(aps)) if aps else 0.0,
        num_queries=n,
        num_skipped=skipped,
    )


def evaluate_closed_set(
    query_emb: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    gallery_emb: npt.ArrayLike,
    gallery_labels: npt.ArrayLike,
    query_cams: npt.ArrayLike | None = None,
    gallery_cams: npt.ArrayLike | None = None,
    ranks: Sequence[int] = (1, 5, 10),
) -> ClosedSetResult:
    """CMC Rank-k and mAP from query / gallery embeddings."""
    return evaluate_closed_set_scores(
        similarity_matrix(query_emb, gallery_emb),
        query_labels,
        gallery_labels,
        query_cams,
        gallery_cams,
        ranks,
    )


# --- open set: verification -----------------------------------------------------------


def pair_scores(embeddings: npt.ArrayLike, labels: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """All-pairs ``(genuine, impostor)`` similarity scores (each unordered pair once)."""
    emb = l2_normalize(embeddings)
    lab = np.asarray(labels)
    s = emb @ emb.T
    iu = np.triu_indices(len(lab), k=1)
    same = lab[iu[0]] == lab[iu[1]]
    vals = s[iu]
    return vals[same], vals[~same]


def far_frr(
    genuine: npt.ArrayLike, impostor: npt.ArrayLike, thresholds: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """``FAR(t) = P(impostor >= t)`` and ``FRR(t) = P(genuine < t)`` for each threshold."""
    gen = np.sort(np.asarray(genuine, dtype=np.float64).ravel())
    imp = np.sort(np.asarray(impostor, dtype=np.float64).ravel())
    t = np.asarray(thresholds, dtype=np.float64).ravel()
    far = (len(imp) - np.searchsorted(imp, t, side="left")) / max(len(imp), 1)
    frr = np.searchsorted(gen, t, side="left") / max(len(gen), 1)
    return far.astype(np.float64), frr.astype(np.float64)


def threshold_at_far(impostor: npt.ArrayLike, target_far: float) -> float:
    """Smallest threshold ``t`` (accept iff ``score >= t``) with ``FAR(t) <= target_far``.

    Built from the impostor scores: at most ``floor(target_far * N)`` of them may be
    accepted, so ``t`` is placed just above the next-largest impostor score.
    """
    if not 0.0 <= target_far <= 1.0:
        raise ValueError("target_far must be in [0, 1]")
    imp = np.sort(np.asarray(impostor, dtype=np.float64).ravel())[::-1]
    if len(imp) == 0:
        return float("-inf")
    allowed = int(np.floor(target_far * len(imp) + 1e-9))
    if allowed >= len(imp):
        return float(imp[-1])
    return float(np.nextafter(imp[allowed], np.inf))


def threshold_at_frr(genuine: npt.ArrayLike, target_frr: float) -> float:
    """Largest threshold ``t`` with ``FRR(t) = P(genuine < t) <= target_frr``."""
    if not 0.0 <= target_frr <= 1.0:
        raise ValueError("target_frr must be in [0, 1]")
    gen = np.sort(np.asarray(genuine, dtype=np.float64).ravel())
    if len(gen) == 0:
        return float("inf")
    allowed = int(np.floor(target_frr * len(gen) + 1e-9))
    if allowed >= len(gen):
        return float(np.nextafter(gen[-1], np.inf))
    return float(gen[allowed])


def tar_at_far(genuine: npt.ArrayLike, impostor: npt.ArrayLike, target_far: float) -> float:
    """True accept rate at the threshold given by ``threshold_at_far``."""
    t = threshold_at_far(impostor, target_far)
    _, frr = far_frr(genuine, impostor, [t])
    return float(1.0 - frr[0])


def equal_error_rate(genuine: npt.ArrayLike, impostor: npt.ArrayLike) -> tuple[float, float]:
    """``(eer, threshold)`` where FAR and FRR are closest (their mean is reported)."""
    cand = np.unique(np.concatenate([np.ravel(genuine), np.ravel(impostor)]).astype(np.float64))
    if len(cand) == 0:
        return 0.0, 0.0
    far, frr = far_frr(genuine, impostor, cand)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0), float(cand[i])


@dataclass(frozen=True, slots=True)
class VerificationResult:
    num_genuine: int
    num_impostor: int
    eer: float
    eer_threshold: float
    tar_at_far: dict[float, float]
    threshold_at_far: dict[float, float]

    def as_dict(self) -> dict[str, float | int]:
        out: dict[str, float | int] = {
            "num_genuine": self.num_genuine,
            "num_impostor": self.num_impostor,
            "eer": self.eer,
            "eer_threshold": self.eer_threshold,
        }
        for far, v in sorted(self.tar_at_far.items()):
            out[f"tar@far={far:g}"] = v
            out[f"threshold@far={far:g}"] = self.threshold_at_far[far]
        return out


def evaluate_verification(
    genuine: npt.ArrayLike,
    impostor: npt.ArrayLike,
    fars: Sequence[float] = (1e-3, 1e-2, 1e-1),
) -> VerificationResult:
    gen = np.asarray(genuine, dtype=np.float64).ravel()
    imp = np.asarray(impostor, dtype=np.float64).ravel()
    eer, eer_t = equal_error_rate(gen, imp)
    return VerificationResult(
        num_genuine=len(gen),
        num_impostor=len(imp),
        eer=eer,
        eer_threshold=eer_t,
        tar_at_far={f: tar_at_far(gen, imp, f) for f in fars},
        threshold_at_far={f: threshold_at_far(imp, f) for f in fars},
    )


# --- open set: identification (watch list) --------------------------------------------


def identity_scores(
    scores: npt.ArrayLike, gallery_labels: npt.ArrayLike
) -> tuple[FloatArray, npt.NDArray[np.generic]]:
    """Collapse ``(P, G)`` sample scores to ``(P, I)`` best-sample scores per identity."""
    s = _as_matrix(scores, "scores")
    gl = np.asarray(gallery_labels)
    ids, inverse = np.unique(gl, return_inverse=True)
    out = np.full((s.shape[0], len(ids)), -np.inf)
    for k in range(len(ids)):
        out[:, k] = s[:, inverse == k].max(axis=1)
    return out, ids


@dataclass(frozen=True, slots=True)
class OpenSetIdentification:
    """Per-probe top-1 results; the basis for every DIR / FAR computation."""

    mated_top_score: FloatArray
    """Top-1 identity score of each mated probe."""

    mated_correct: npt.NDArray[np.bool_]
    """Whether that top-1 identity is the probe's true identity."""

    nonmated_top_score: FloatArray

    def dir_far(self, thresholds: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Rank-1 ``DIR(t)`` and ``FAR(t)`` (FPIR) for each threshold."""
        t = np.asarray(thresholds, dtype=np.float64).ravel()
        if len(self.mated_top_score):
            ok = self.mated_correct[:, None] & (self.mated_top_score[:, None] >= t[None, :])
            dir_ = ok.mean(axis=0)
        else:
            dir_ = np.zeros_like(t)
        if len(self.nonmated_top_score):
            far = (self.nonmated_top_score[:, None] >= t[None, :]).mean(axis=0)
        else:
            far = np.zeros_like(t)
        return dir_.astype(np.float64), far.astype(np.float64)

    def threshold_at_far(self, target_far: float) -> float:
        return threshold_at_far(self.nonmated_top_score, target_far)

    def dir_at_far(self, target_far: float) -> float:
        dir_, _ = self.dir_far([self.threshold_at_far(target_far)])
        return float(dir_[0])

    @property
    def rank1_closed(self) -> float:
        """Rank-1 accuracy of mated probes ignoring thresholds."""
        return float(self.mated_correct.mean()) if len(self.mated_correct) else 0.0


def open_set_identification(
    probe_emb: npt.ArrayLike,
    probe_labels: npt.ArrayLike,
    gallery_emb: npt.ArrayLike,
    gallery_labels: npt.ArrayLike,
) -> OpenSetIdentification:
    """Split probes into mated / non-mated by whether their label is in the gallery."""
    s = similarity_matrix(probe_emb, gallery_emb)
    per_id, ids = identity_scores(s, gallery_labels)
    pl = np.asarray(probe_labels)
    best = np.argmax(per_id, axis=1)
    top = per_id[np.arange(len(pl)), best]
    mated = np.isin(pl, ids)
    return OpenSetIdentification(
        mated_top_score=top[mated],
        mated_correct=ids[best[mated]] == pl[mated],
        nonmated_top_score=top[~mated],
    )


# --- resolver thresholds ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThresholdChoice:
    """Suggested ``ResolverConfig.accept_threshold`` / ``reject_threshold``."""

    accept_threshold: float
    reject_threshold: float
    target_far: float
    target_frr: float
    far_at_accept: float
    frr_at_accept: float
    far_at_reject: float
    frr_at_reject: float

    def as_dict(self) -> dict[str, float]:
        return {
            "accept_threshold": self.accept_threshold,
            "reject_threshold": self.reject_threshold,
            "target_far": self.target_far,
            "target_frr": self.target_frr,
            "far_at_accept": self.far_at_accept,
            "frr_at_accept": self.frr_at_accept,
            "far_at_reject": self.far_at_reject,
            "frr_at_reject": self.frr_at_reject,
        }


def select_resolver_thresholds(
    genuine: npt.ArrayLike,
    impostor: npt.ArrayLike,
    target_far: float = 0.01,
    target_frr: float = 0.01,
) -> ThresholdChoice:
    """Pick open-set thresholds for the resolver.

    * ``accept_threshold``: smallest score with ``FAR <= target_far`` - matching an existing
      identity at or above it wrongly merges at most ``target_far`` of impostors.
    * ``reject_threshold``: largest score with ``FRR <= target_frr`` - below it a track is
      declared a new identity while losing at most ``target_frr`` of genuine matches.
      It is capped at ``accept_threshold`` (the band in between means "undecided, keep
      collecting evidence").

    For the resolver, ``genuine`` / ``impostor`` should be *top-1 gallery* scores of mated /
    non-mated tracks (``OpenSetIdentification.mated_top_score[mated_correct]`` and
    ``nonmated_top_score``); pair scores also work as an approximation. Both thresholds are
    clipped to ``[0, 1]`` because ``ResolverConfig`` stores them as probabilities.
    """
    gen = np.asarray(genuine, dtype=np.float64).ravel()
    imp = np.asarray(impostor, dtype=np.float64).ravel()
    accept = float(np.clip(threshold_at_far(imp, target_far), 0.0, 1.0))
    reject = float(np.clip(threshold_at_frr(gen, target_frr), 0.0, 1.0))
    reject = min(reject, accept)
    far, frr = far_frr(gen, imp, [accept, reject])
    return ThresholdChoice(
        accept_threshold=accept,
        reject_threshold=reject,
        target_far=target_far,
        target_frr=target_frr,
        far_at_accept=float(far[0]),
        frr_at_accept=float(frr[0]),
        far_at_reject=float(far[1]),
        frr_at_reject=float(frr[1]),
    )
