"""Identity metrics over sequences in MOTChallenge format.

A MOT file has one row per box: ``frame, id, x, y, w, h, conf, class, visibility`` (frames
are 1-based, boxes are top-left ``x, y`` plus size in pixels; extra columns are optional).

Metrics:
    * **CLEAR MOT** (Bernardin & Stiefelhagen 2008): per-frame matching at
      ``IoU >= iou_threshold``, keeping last frame's correspondences when still valid, then
      Hungarian on the rest. ``MOTA = 1 - (FN + FP + IDSW) / num_gt``; ``MOTP`` = mean IoU of
      matches; ``IDSW`` = a GT identity matched to a different prediction than the last time
      it was matched; ``Frag`` = a GT trajectory going from tracked to untracked and being
      tracked again later (each interruption counts once).
    * **Identity metrics** (Ristani et al. 2016): one global one-to-one assignment between
      GT and predicted identities maximising the number of frames where they overlap with
      ``IoU >= iou_threshold``. ``IDTP`` = matched frames under that assignment,
      ``IDFP = num_pred - IDTP``, ``IDFN = num_gt - IDTP``; ``IDP = IDTP / (IDTP + IDFP)``,
      ``IDR = IDTP / (IDTP + IDFN)``, ``IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)``.
    * **HOTA** (Luiten et al. 2021), TrackEval algorithm, averaged over
      ``alpha = 0.05 .. 0.95``: ``HOTA = sqrt(DetA * AssA)``.
    * **Long-term identity** (Recognar-specific, see ``long_term_identity``): for every GT
      identity that leaves and comes back (gap > ``gap_s`` seconds, or a new session), was
      it given the same gid as before? Plus the false-merge rate (one gid covering two GT
      identities).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eval.metrics.assignment import iou_matrix, linear_sum_assignment, xywh_to_xyxy

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

_EPS = 1e-9


@dataclass(frozen=True)
class MotData:
    """Boxes of one sequence. ``boxes`` are ``x, y, w, h`` like the MOT text format."""

    frames: IntArray
    ids: IntArray
    boxes: FloatArray
    conf: FloatArray
    classes: IntArray
    visibility: FloatArray

    def __post_init__(self) -> None:
        n = len(self.frames)
        if self.boxes.shape != (n, 4):
            raise ValueError(f"boxes must be ({n}, 4), got {self.boxes.shape}")
        for name in ("ids", "conf", "classes", "visibility"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} must have {n} rows")

    @classmethod
    def from_rows(cls, rows: Iterable[Sequence[float]]) -> MotData:
        """Build from rows ``(frame, id, x, y, w, h[, conf, class, visibility])``."""
        data = [list(r) for r in rows]
        if not data:
            return cls.empty()
        width = max(len(r) for r in data)
        if width < 6:
            raise ValueError("MOT rows need at least 6 columns")
        defaults = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        arr = np.array([r + defaults[len(r) :] for r in data], dtype=np.float64)[:, :9]
        if arr.shape[1] < 9:
            pad = np.tile(np.array(defaults[arr.shape[1] :]), (len(arr), 1))
            arr = np.hstack([arr, pad])
        return cls(
            frames=arr[:, 0].astype(np.int64),
            ids=arr[:, 1].astype(np.int64),
            boxes=arr[:, 2:6].copy(),
            conf=arr[:, 6].copy(),
            classes=arr[:, 7].astype(np.int64),
            visibility=arr[:, 8].copy(),
        )

    @classmethod
    def empty(cls) -> MotData:
        z = np.zeros(0, dtype=np.int64)
        return cls(z, z.copy(), np.zeros((0, 4)), np.zeros(0), z.copy(), np.zeros(0))

    def __len__(self) -> int:
        return len(self.frames)

    def select(self, mask: npt.NDArray[np.bool_]) -> MotData:
        return MotData(
            self.frames[mask],
            self.ids[mask],
            self.boxes[mask],
            self.conf[mask],
            self.classes[mask],
            self.visibility[mask],
        )

    def with_ids(self, ids: IntArray) -> MotData:
        return MotData(self.frames, ids, self.boxes, self.conf, self.classes, self.visibility)

    def with_frame_offset(self, offset: int) -> MotData:
        return MotData(
            self.frames + offset, self.ids, self.boxes, self.conf, self.classes, self.visibility
        )

    @property
    def num_frames(self) -> int:
        return int(np.max(self.frames)) if len(self) else 0

    def by_frame(self) -> dict[int, tuple[IntArray, FloatArray]]:
        """frame -> (ids, xyxy boxes)."""
        out: dict[int, tuple[IntArray, FloatArray]] = {}
        if not len(self):
            return out
        xyxy = xywh_to_xyxy(self.boxes)
        order = np.argsort(self.frames, kind="stable")
        frames = self.frames[order]
        uniq, starts = np.unique(frames, return_index=True)
        ends = [*starts[1:], len(frames)]
        for f, s, e in zip(uniq, starts, ends, strict=True):
            idx = order[s:e]
            out[int(f)] = (self.ids[idx], xyxy[idx])
        return out


def concat(parts: Sequence[MotData]) -> MotData:
    if not parts:
        return MotData.empty()
    return MotData(
        np.concatenate([p.frames for p in parts]),
        np.concatenate([p.ids for p in parts]),
        np.concatenate([p.boxes for p in parts]).reshape(-1, 4),
        np.concatenate([p.conf for p in parts]),
        np.concatenate([p.classes for p in parts]),
        np.concatenate([p.visibility for p in parts]),
    )


def load_mot(
    path: str | Path,
    min_conf: float | None = None,
    classes: Sequence[int] | None = None,
    min_visibility: float | None = None,
) -> MotData:
    """Read a MOT text file. For MOT17/20 ground truth use ``min_conf=1, classes=(1,)``
    (the "consider" flag and the pedestrian class). Distractor classes are simply dropped:
    official MOTChallenge evaluation additionally removes predictions matched to them, so
    FP counts here are slightly pessimistic."""
    rows: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line:
                rows.append([float(v) for v in line.replace(" ", "").split(",")])
    data = MotData.from_rows(rows)
    mask = np.ones(len(data), dtype=bool)
    if min_conf is not None:
        mask &= data.conf >= min_conf
    if classes is not None:
        mask &= np.isin(data.classes, np.asarray(classes))
    if min_visibility is not None:
        mask &= data.visibility >= min_visibility
    return data.select(mask)


def save_mot(data: MotData, path: str | Path) -> Path:
    """Write MOT text (``frame,id,x,y,w,h,conf,-1,-1,-1`` like tracker outputs)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((data.ids, data.frames))
    with target.open("w", encoding="utf-8") as fh:
        for i in order:
            x, y, w, h = (float(v) for v in data.boxes[i])
            fh.write(
                f"{int(data.frames[i])},{int(data.ids[i])},{x:.2f},{y:.2f},{w:.2f},{h:.2f},"
                f"{float(data.conf[i]):.4f},-1,-1,-1\n"
            )
    return target


# --- per-frame matching (CLEAR MOT) ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameMatch:
    frame: int
    gt_ids: IntArray
    """All GT ids present in the frame."""

    pred_ids: IntArray
    matches: dict[int, int]
    """gt id -> pred id matched in this frame."""

    ious: dict[int, float]
    """gt id -> IoU of its match."""


def match_frames(gt: MotData, pred: MotData, iou_threshold: float = 0.5) -> list[FrameMatch]:
    """CLEAR-MOT style per-frame matching with continuity (see module docstring)."""
    gt_f = gt.by_frame()
    pr_f = pred.by_frame()
    prev: dict[int, int] = {}
    out: list[FrameMatch] = []
    empty_ids = np.zeros(0, dtype=np.int64)
    empty_boxes = np.zeros((0, 4))
    for f in sorted(set(gt_f) | set(pr_f)):
        g_ids, g_boxes = gt_f.get(f, (empty_ids, empty_boxes))
        p_ids, p_boxes = pr_f.get(f, (empty_ids, empty_boxes))
        iou = iou_matrix(g_boxes, p_boxes)
        valid = iou >= iou_threshold - _EPS
        matches: dict[int, int] = {}
        ious: dict[int, float] = {}
        g_used = np.zeros(len(g_ids), dtype=bool)
        p_used = np.zeros(len(p_ids), dtype=bool)
        p_index = {int(p): j for j, p in enumerate(p_ids)}
        for i, g in enumerate(g_ids):
            j = p_index.get(prev.get(int(g), -(10**18)))
            if j is not None and valid[i, j] and not p_used[j]:
                matches[int(g)] = int(p_ids[j])
                ious[int(g)] = float(iou[i, j])
                g_used[i] = True
                p_used[j] = True
        gi = np.flatnonzero(~g_used)
        pj = np.flatnonzero(~p_used)
        if len(gi) and len(pj):
            sub_valid = valid[np.ix_(gi, pj)]
            cost = np.where(sub_valid, 1.0 - iou[np.ix_(gi, pj)], 2.0)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if sub_valid[r, c]:
                    i, j = int(gi[r]), int(pj[c])
                    matches[int(g_ids[i])] = int(p_ids[j])
                    ious[int(g_ids[i])] = float(iou[i, j])
        for g, p in matches.items():
            prev[g] = p
        out.append(FrameMatch(f, g_ids.copy(), p_ids.copy(), matches, ious))
    return out


@dataclass(frozen=True, slots=True)
class ClearResult:
    mota: float
    motp: float
    num_gt: int
    num_pred: int
    num_matches: int
    fp: int
    fn: int
    id_switches: int
    fragmentations: int
    mostly_tracked: int
    mostly_lost: int
    num_gt_ids: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "MOTA": self.mota,
            "MOTP": self.motp,
            "num_gt": self.num_gt,
            "num_pred": self.num_pred,
            "num_matches": self.num_matches,
            "FP": self.fp,
            "FN": self.fn,
            "IDSW": self.id_switches,
            "Frag": self.fragmentations,
            "MT": self.mostly_tracked,
            "ML": self.mostly_lost,
            "num_gt_ids": self.num_gt_ids,
        }


def clear_mot(
    gt: MotData,
    pred: MotData,
    iou_threshold: float = 0.5,
    frame_matches: Sequence[FrameMatch] | None = None,
) -> ClearResult:
    fms = match_frames(gt, pred, iou_threshold) if frame_matches is None else frame_matches
    last_pred: dict[int, int] = {}
    tracked_seq: dict[int, list[bool]] = {}
    idsw = 0
    n_match = 0
    iou_sum = 0.0
    for fm in fms:
        for g_raw in fm.gt_ids:
            g = int(g_raw)
            p = fm.matches.get(g)
            tracked_seq.setdefault(g, []).append(p is not None)
            if p is None:
                continue
            n_match += 1
            iou_sum += fm.ious[g]
            if g in last_pred and last_pred[g] != p:
                idsw += 1
            last_pred[g] = p
    frag = 0
    mt = ml = 0
    for seq in tracked_seq.values():
        arr = np.asarray(seq, dtype=np.int8)
        drops = np.flatnonzero(np.diff(arr) == -1)
        if len(drops):
            # an interruption counts only if the trajectory is tracked again afterwards
            later = np.flatnonzero(arr)
            frag += int(np.sum(drops < np.max(later)))
        ratio = arr.mean() if len(arr) else 0.0
        mt += int(ratio >= 0.8)
        ml += int(ratio < 0.2)
    num_gt = len(gt)
    num_pred = len(pred)
    fn = num_gt - n_match
    fp = num_pred - n_match
    return ClearResult(
        mota=1.0 - (fn + fp + idsw) / num_gt if num_gt else 0.0,
        motp=iou_sum / n_match if n_match else 0.0,
        num_gt=num_gt,
        num_pred=num_pred,
        num_matches=n_match,
        fp=fp,
        fn=fn,
        id_switches=idsw,
        fragmentations=frag,
        mostly_tracked=mt,
        mostly_lost=ml,
        num_gt_ids=len(tracked_seq),
    )


# --- identity metrics (IDF1) ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdentityResult:
    idf1: float
    idp: float
    idr: float
    idtp: int
    idfp: int
    idfn: int
    assignment: dict[int, int]
    """gt id -> pred id of the global identity assignment."""

    def as_dict(self) -> dict[str, float | int]:
        return {
            "IDF1": self.idf1,
            "IDP": self.idp,
            "IDR": self.idr,
            "IDTP": self.idtp,
            "IDFP": self.idfp,
            "IDFN": self.idfn,
        }


def identity_metrics(gt: MotData, pred: MotData, iou_threshold: float = 0.5) -> IdentityResult:
    g_uniq, g_inv = np.unique(gt.ids, return_inverse=True)
    p_uniq, p_inv = np.unique(pred.ids, return_inverse=True)
    overlap = np.zeros((len(g_uniq), len(p_uniq)))
    gt_f = gt.by_frame()
    pr_f = pred.by_frame()
    g_pos = {int(v): i for i, v in enumerate(g_uniq)}
    p_pos = {int(v): i for i, v in enumerate(p_uniq)}
    for f, (g_ids, g_boxes) in gt_f.items():
        if f not in pr_f:
            continue
        p_ids, p_boxes = pr_f[f]
        ok = iou_matrix(g_boxes, p_boxes) >= iou_threshold - _EPS
        gi, pj = np.nonzero(ok)
        if len(gi):
            rows = np.array([g_pos[int(g_ids[i])] for i in gi])
            cols = np.array([p_pos[int(p_ids[j])] for j in pj])
            np.add.at(overlap, (rows, cols), 1.0)
    del g_inv, p_inv
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    idtp = round(float(overlap[rows, cols].sum())) if len(rows) else 0
    assignment = {
        int(g_uniq[r]): int(p_uniq[c]) for r, c in zip(rows, cols, strict=True) if overlap[r, c]
    }
    idfp = len(pred) - idtp
    idfn = len(gt) - idtp
    return IdentityResult(
        idf1=2 * idtp / (2 * idtp + idfp + idfn) if (idtp + idfp + idfn) else 0.0,
        idp=idtp / (idtp + idfp) if (idtp + idfp) else 0.0,
        idr=idtp / (idtp + idfn) if (idtp + idfn) else 0.0,
        idtp=idtp,
        idfp=idfp,
        idfn=idfn,
        assignment=assignment,
    )


# --- HOTA -------------------------------------------------------------------------------

HOTA_ALPHAS: FloatArray = np.arange(0.05, 0.99, 0.05)


@dataclass(frozen=True, slots=True)
class HotaResult:
    hota: float
    deta: float
    assa: float
    loca: float
    hota_per_alpha: FloatArray

    def as_dict(self) -> dict[str, float]:
        return {"HOTA": self.hota, "DetA": self.deta, "AssA": self.assa, "LocA": self.loca}


def hota(gt: MotData, pred: MotData) -> HotaResult:  # noqa: PLR0915
    """HOTA following TrackEval's implementation (IoU similarity)."""
    g_uniq = np.unique(gt.ids)
    p_uniq = np.unique(pred.ids)
    g_pos = {int(v): i for i, v in enumerate(g_uniq)}
    p_pos = {int(v): i for i, v in enumerate(p_uniq)}
    gt_f = gt.by_frame()
    pr_f = pred.by_frame()
    empty_ids = np.zeros(0, dtype=np.int64)
    empty_boxes = np.zeros((0, 4))
    frames = sorted(set(gt_f) | set(pr_f))
    per_frame: list[tuple[IntArray, IntArray, FloatArray]] = []
    for f in frames:
        g_ids, g_boxes = gt_f.get(f, (empty_ids, empty_boxes))
        p_ids, p_boxes = pr_f.get(f, (empty_ids, empty_boxes))
        gi = np.array([g_pos[int(v)] for v in g_ids], dtype=np.int64)
        pj = np.array([p_pos[int(v)] for v in p_ids], dtype=np.int64)
        per_frame.append((gi, pj, iou_matrix(g_boxes, p_boxes)))

    na = len(HOTA_ALPHAS)
    potential = np.zeros((len(g_uniq), len(p_uniq)))
    gt_count = np.zeros((len(g_uniq), 1))
    pr_count = np.zeros((1, len(p_uniq)))
    for gi, pj, sim in per_frame:
        if len(gi) and len(pj):
            denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.zeros_like(sim)
            mask = denom > _EPS
            sim_iou[mask] = sim[mask] / denom[mask]
            potential[gi[:, None], pj[None, :]] += sim_iou
        gt_count[gi] += 1
        pr_count[0, pj] += 1
    global_align = potential / np.maximum(gt_count + pr_count - potential, _EPS)

    tp = np.zeros(na)
    fn = np.zeros(na)
    fp = np.zeros(na)
    loc = np.zeros(na)
    matches_count = np.zeros((na, len(g_uniq), len(p_uniq)))
    for gi, pj, sim in per_frame:
        if not len(gi):
            fp += len(pj)
            continue
        if not len(pj):
            fn += len(gi)
            continue
        score = global_align[gi[:, None], pj[None, :]] * sim
        rows, cols = linear_sum_assignment(score, maximize=True)
        for a, alpha in enumerate(HOTA_ALPHAS):
            ok = sim[rows, cols] >= alpha - np.finfo(float).eps
            r, c = rows[ok], cols[ok]
            n = len(r)
            tp[a] += n
            fn[a] += len(gi) - n
            fp[a] += len(pj) - n
            if n:
                loc[a] += sim[r, c].sum()
                np.add.at(matches_count[a], (gi[r], pj[c]), 1.0)

    assa = np.zeros(na)
    for a in range(na):
        mc = matches_count[a]
        ass = mc / np.maximum(1.0, gt_count + pr_count - mc)
        assa[a] = (mc * ass).sum() / max(1.0, tp[a])
    deta = tp / np.maximum(1.0, tp + fn + fp)
    hota_a = np.sqrt(deta * assa)
    loca = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)
    return HotaResult(
        hota=float(hota_a.mean()),
        deta=float(deta.mean()),
        assa=float(assa.mean()),
        loca=float(loca.mean()),
        hota_per_alpha=hota_a,
    )


# --- long-term identity (Recognar) ------------------------------------------------------


@dataclass(frozen=True)
class Session:
    """One recording / program run. Frame ``f`` (1-based) happens at
    ``start_time + (f - 1) / fps`` seconds.

    GT ids must refer to the same physical identity across sessions, and predicted ids must
    share one namespace across sessions (e.g. one integer per gid string)."""

    name: str
    gt: MotData
    pred: MotData
    fps: float
    start_time: float = 0.0

    def time_of(self, frame: int) -> float:
        return self.start_time + (frame - 1) / self.fps


@dataclass(frozen=True, slots=True)
class Visit:
    gt_id: int
    session: str
    start: float
    end: float
    num_frames: int
    num_matched: int
    gid: int | None
    """Majority predicted id over the matched frames of the visit."""


@dataclass(frozen=True, slots=True)
class Reentry:
    gt_id: int
    session: str
    time: float
    absence_s: float | None
    """Seconds since the previous visit ended (None across sessions)."""

    cross_session: bool
    previous_gid: int | None
    gid: int | None

    @property
    def evaluable(self) -> bool:
        return self.gid is not None and self.previous_gid is not None

    @property
    def same_gid(self) -> bool:
        return self.evaluable and self.gid == self.previous_gid


@dataclass(frozen=True)
class LongTermResult:
    num_gt_identities: int
    num_visits: int
    num_reentries: int
    num_evaluable: int
    """Re-entries where both this and the previous visit got a gid."""

    num_reidentified: int
    reid_after_absence_rate: float
    """``num_reidentified / num_evaluable``: back with the same gid it had before."""

    within_session_rate: float | None
    cross_session_rate: float | None
    num_pred_gids: int
    num_merged_gids: int
    false_merge_rate: float
    """Fraction of gids (assigned to at least one GT visit) shared by two or more GT
    identities."""

    num_merged_gt_pairs: int
    gt_identities_in_merges: int
    mean_gids_per_gt: float
    reentries: list[Reentry] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "num_gt_identities": self.num_gt_identities,
            "num_visits": self.num_visits,
            "num_reentries": self.num_reentries,
            "num_evaluable_reentries": self.num_evaluable,
            "num_reidentified": self.num_reidentified,
            "reid_after_absence_rate": self.reid_after_absence_rate,
            "reid_within_session_rate": self.within_session_rate,
            "reid_cross_session_rate": self.cross_session_rate,
            "num_pred_gids": self.num_pred_gids,
            "num_merged_gids": self.num_merged_gids,
            "false_merge_rate": self.false_merge_rate,
            "num_merged_gt_pairs": self.num_merged_gt_pairs,
            "gt_identities_in_merges": self.gt_identities_in_merges,
            "mean_gids_per_gt": self.mean_gids_per_gt,
        }


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def long_term_identity(  # noqa: PLR0912
    sessions: Sequence[Session],
    gap_s: float = 5.0,
    iou_threshold: float = 0.5,
) -> LongTermResult:
    """Re-identification-after-absence and false-merge rates.

    1. Each session's GT is matched to its predictions per frame (``match_frames``).
    2. Each GT identity's presence is split into **visits**: a new visit starts when the
       identity was absent from the GT for more than ``gap_s`` seconds, or in a new session.
       A visit's gid is the most frequent predicted id among its matched frames (None if it
       was never matched, e.g. missed by the detector).
    3. Each visit after the first is a **re-entry**. It is *evaluable* if it and the most
       recent earlier visit with a gid both have one; it is *re-identified* if both gids are
       equal. ``reid_after_absence_rate = re-identified / evaluable``, also split by
       within-session and cross-session re-entries.
    4. **False merges**: gids that were the visit gid of two or more GT identities.
    """
    if gap_s < 0:
        raise ValueError("gap_s must be >= 0")
    visits: list[Visit] = []
    for sess in sessions:
        fms = match_frames(sess.gt, sess.pred, iou_threshold)
        timeline: dict[int, list[tuple[float, int | None]]] = {}
        for fm in fms:
            t = sess.time_of(fm.frame)
            for g in fm.gt_ids:
                timeline.setdefault(int(g), []).append((t, fm.matches.get(int(g))))
        for g, obs in timeline.items():
            obs.sort(key=lambda o: o[0])
            current: list[tuple[float, int | None]] = []
            for item in obs:
                if current and item[0] - current[-1][0] > gap_s + _EPS:
                    visits.append(_make_visit(g, sess.name, current))
                    current = []
                current.append(item)
            if current:
                visits.append(_make_visit(g, sess.name, current))

    session_order = {s.name: i for i, s in enumerate(sessions)}
    visits.sort(key=lambda v: (v.gt_id, session_order[v.session], v.start))

    reentries: list[Reentry] = []
    by_gt: dict[int, list[Visit]] = {}
    for v in visits:
        by_gt.setdefault(v.gt_id, []).append(v)
    for g, vs in by_gt.items():
        last_with_gid: Visit | None = None
        for k, v in enumerate(vs):
            if k > 0:
                prev = vs[k - 1]
                cross = prev.session != v.session
                reentries.append(
                    Reentry(
                        gt_id=g,
                        session=v.session,
                        time=v.start,
                        absence_s=None if cross else v.start - prev.end,
                        cross_session=cross,
                        previous_gid=None if last_with_gid is None else last_with_gid.gid,
                        gid=v.gid,
                    )
                )
            if v.gid is not None:
                last_with_gid = v

    evaluable = [r for r in reentries if r.evaluable]
    ok = [r for r in evaluable if r.same_gid]
    within = [r for r in evaluable if not r.cross_session]
    across = [r for r in evaluable if r.cross_session]

    gid_to_gts: dict[int, set[int]] = {}
    gt_to_gids: dict[int, set[int]] = {}
    for v in visits:
        if v.gid is not None:
            gid_to_gts.setdefault(v.gid, set()).add(v.gt_id)
            gt_to_gids.setdefault(v.gt_id, set()).add(v.gid)
    merged = {gid: gts for gid, gts in gid_to_gts.items() if len(gts) > 1}
    pairs: set[tuple[int, int]] = set()
    for gts in merged.values():
        srt = sorted(gts)
        pairs.update((a, b) for i, a in enumerate(srt) for b in srt[i + 1 :])
    in_merges = set().union(*merged.values()) if merged else set()

    return LongTermResult(
        num_gt_identities=len(by_gt),
        num_visits=len(visits),
        num_reentries=len(reentries),
        num_evaluable=len(evaluable),
        num_reidentified=len(ok),
        reid_after_absence_rate=len(ok) / len(evaluable) if evaluable else 0.0,
        within_session_rate=_rate(sum(r.same_gid for r in within), len(within)),
        cross_session_rate=_rate(sum(r.same_gid for r in across), len(across)),
        num_pred_gids=len(gid_to_gts),
        num_merged_gids=len(merged),
        false_merge_rate=len(merged) / len(gid_to_gts) if gid_to_gts else 0.0,
        num_merged_gt_pairs=len(pairs),
        gt_identities_in_merges=len(in_merges),
        mean_gids_per_gt=(
            float(np.mean([len(s) for s in gt_to_gids.values()])) if gt_to_gids else 0.0
        ),
        reentries=reentries,
        visits=visits,
    )


def _make_visit(gt_id: int, session: str, obs: list[tuple[float, int | None]]) -> Visit:
    matched = [p for _, p in obs if p is not None]
    gid: int | None = None
    if matched:
        counts = Counter(matched)
        best = max(counts.values())
        gid = next(p for p in matched if counts[p] == best)  # earliest among ties
    return Visit(
        gt_id=gt_id,
        session=session,
        start=obs[0][0],
        end=obs[-1][0],
        num_frames=len(obs),
        num_matched=len(matched),
        gid=gid,
    )


def concat_sessions(sessions: Sequence[Session]) -> tuple[MotData, MotData]:
    """GT and predictions of all sessions on one frame axis (for global IDF1 / HOTA across
    sessions): session ``k`` frames are offset by the total length of sessions ``< k``."""
    gts: list[MotData] = []
    preds: list[MotData] = []
    offset = 0
    for s in sessions:
        gts.append(s.gt.with_frame_offset(offset))
        preds.append(s.pred.with_frame_offset(offset))
        offset += max(s.gt.num_frames, s.pred.num_frames)
    return concat(gts), concat(preds)
