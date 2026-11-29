"""Static / semi-static landmark identity metrics.

Input: ground-truth landmark positions and a list of observations, each carrying the
predicted gid and either the GT landmark it belongs to or an observed world position (then
assigned to the nearest GT landmark within ``max_assoc_dist_m``, else dropped as clutter).

Observations are grouped into **visits** per GT landmark: a new visit starts when the
``pass_id`` changes (e.g. a new lap / session) or, if pass ids are not given, when the gap
since the previous observation of that landmark exceeds ``gap_s``.

Metrics:
    * ``revisit_consistency``: fraction of revisits (visits after the first) whose majority
      gid equals the majority gid of the landmark's *first* visit (the identity the client
      learnt). WP-B acceptance: >= 0.98.
    * ``observation_consistency``: fraction of observations whose gid equals their landmark's
      overall majority gid.
    * ``wrong_merge_rate``: fraction of predicted gids whose observations cover two or more
      GT landmarks; ``merges_beyond_distance`` counts merged GT pairs further apart than
      ``merge_distance_m`` (WP-B acceptance: 0 merges at > 2R).
    * ``mean_gids_per_landmark``: fragmentation (1.0 is ideal).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LandmarkObservation:
    gid: str
    timestamp: float
    gt_id: str | None = None
    position: FloatArray | None = None
    pass_id: int | None = None


@dataclass(frozen=True)
class LandmarkResult:
    num_landmarks_seen: int
    num_observations: int
    num_unassigned: int
    num_revisits: int
    num_consistent_revisits: int
    revisit_consistency: float
    observation_consistency: float
    num_gids: int
    num_merged_gids: int
    wrong_merge_rate: float
    merges_beyond_distance: int
    mean_gids_per_landmark: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "num_landmarks_seen": self.num_landmarks_seen,
            "num_observations": self.num_observations,
            "num_unassigned": self.num_unassigned,
            "num_revisits": self.num_revisits,
            "num_consistent_revisits": self.num_consistent_revisits,
            "revisit_consistency": self.revisit_consistency,
            "observation_consistency": self.observation_consistency,
            "num_gids": self.num_gids,
            "num_merged_gids": self.num_merged_gids,
            "wrong_merge_rate": self.wrong_merge_rate,
            "merges_beyond_distance": self.merges_beyond_distance,
            "mean_gids_per_landmark": self.mean_gids_per_landmark,
        }


def _majority(gids: Sequence[str]) -> str:
    counts = Counter(gids)
    best = max(counts.values())
    return next(g for g in gids if counts[g] == best)


def landmark_metrics(
    gt_positions: Mapping[str, npt.ArrayLike],
    observations: Sequence[LandmarkObservation],
    max_assoc_dist_m: float = 1.0,
    gap_s: float = 30.0,
    merge_distance_m: float | None = None,
) -> LandmarkResult:
    ids = list(gt_positions)
    pos = (
        np.array([np.asarray(gt_positions[i], dtype=np.float64) for i in ids])
        if ids
        else np.zeros((0, 3))
    )

    assigned: dict[str, list[LandmarkObservation]] = {}
    unassigned = 0
    for ob in observations:
        gt = ob.gt_id
        if gt is None and ob.position is not None and ids:
            d = np.linalg.norm(pos - np.asarray(ob.position, dtype=np.float64), axis=1)
            k = int(np.argmin(d))
            gt = ids[k] if d[k] <= max_assoc_dist_m else None
        if gt is None or gt not in gt_positions:
            unassigned += 1
            continue
        assigned.setdefault(gt, []).append(ob)

    revisits = consistent = 0
    obs_ok = obs_total = 0
    gid_to_gts: dict[str, set[str]] = {}
    gids_per_lm: list[int] = []
    for gt, unsorted in assigned.items():
        obs = sorted(unsorted, key=lambda o: o.timestamp)
        visits: list[list[LandmarkObservation]] = []
        for ob in obs:
            if visits:
                last = visits[-1][-1]
                new = (
                    ob.pass_id != last.pass_id
                    if ob.pass_id is not None or last.pass_id is not None
                    else ob.timestamp - last.timestamp > gap_s
                )
                if not new:
                    visits[-1].append(ob)
                    continue
            visits.append([ob])
        first_gid = _majority([o.gid for o in visits[0]])
        for v in visits[1:]:
            revisits += 1
            consistent += _majority([o.gid for o in v]) == first_gid
        overall = _majority([o.gid for o in obs])
        obs_ok += sum(o.gid == overall for o in obs)
        obs_total += len(obs)
        gids = {o.gid for o in obs}
        gids_per_lm.append(len(gids))
        for g in gids:
            gid_to_gts.setdefault(g, set()).add(gt)

    merged = {g: gts for g, gts in gid_to_gts.items() if len(gts) > 1}
    beyond = 0
    if merge_distance_m is not None:
        pairs: set[tuple[str, str]] = set()
        for gts in merged.values():
            srt = sorted(gts)
            pairs.update((a, b) for i, a in enumerate(srt) for b in srt[i + 1 :])
        for a, b in pairs:
            dist = np.linalg.norm(
                np.asarray(gt_positions[a], dtype=np.float64)
                - np.asarray(gt_positions[b], dtype=np.float64)
            )
            beyond += int(dist > merge_distance_m)

    return LandmarkResult(
        num_landmarks_seen=len(assigned),
        num_observations=len(observations),
        num_unassigned=unassigned,
        num_revisits=revisits,
        num_consistent_revisits=consistent,
        revisit_consistency=consistent / revisits if revisits else 0.0,
        observation_consistency=obs_ok / obs_total if obs_total else 0.0,
        num_gids=len(gid_to_gts),
        num_merged_gids=len(merged),
        wrong_merge_rate=len(merged) / len(gid_to_gts) if gid_to_gts else 0.0,
        merges_beyond_distance=beyond,
        mean_gids_per_landmark=float(np.mean(gids_per_lm)) if gids_per_lm else 0.0,
    )
