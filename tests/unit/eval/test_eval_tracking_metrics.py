from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eval.metrics.landmarks import LandmarkObservation, landmark_metrics
from eval.metrics.tracking import (
    MotData,
    Session,
    clear_mot,
    concat_sessions,
    hota,
    identity_metrics,
    load_mot,
    long_term_identity,
    save_mot,
)


def _box(x: float) -> list[float]:
    return [x, 0.0, 10.0, 10.0]


def _mot(rows: list[tuple[int, int, float]]) -> MotData:
    return MotData.from_rows([[f, i, *_box(x)] for f, i, x in rows])


def test_perfect_tracking() -> None:
    gt = _mot([(1, 1, 0), (2, 1, 0), (1, 2, 50), (2, 2, 50)])
    pred = _mot([(1, 7, 0), (2, 7, 0), (1, 8, 50), (2, 8, 50)])
    c = clear_mot(gt, pred)
    assert (c.mota, c.motp, c.id_switches, c.fp, c.fn) == (1.0, 1.0, 0, 0, 0)
    i = identity_metrics(gt, pred)
    assert i.idf1 == 1.0 and i.assignment == {1: 7, 2: 8}
    h = hota(gt, pred)
    assert h.hota == pytest.approx(1.0)


def test_id_switch_and_idf1_hand_computed() -> None:
    # GT id 1 present in frames 1-4; predicted id 10 for frames 1-2, id 20 for frames 3-4
    gt = _mot([(f, 1, 0) for f in range(1, 5)])
    pred = _mot([(1, 10, 0), (2, 10, 0), (3, 20, 0), (4, 20, 0)])
    c = clear_mot(gt, pred)
    assert c.id_switches == 1 and c.mota == pytest.approx(0.75)
    i = identity_metrics(gt, pred)
    # IDTP = 2, IDFP = 2, IDFN = 2 -> IDF1 = 4 / 8
    assert (i.idtp, i.idfp, i.idfn) == (2, 2, 2)
    assert i.idf1 == pytest.approx(0.5) and i.idp == 0.5 and i.idr == 0.5
    # HOTA: DetA = 1; each match has Ass-IoU = 2 / (4 + 2 - 2) = 1/2 -> AssA = 1/2
    h = hota(gt, pred)
    assert h.deta == pytest.approx(1.0)
    assert h.assa == pytest.approx(0.5)
    assert h.hota == pytest.approx(np.sqrt(0.5))


def test_fragmentation_fp_fn() -> None:
    gt = _mot([(f, 1, 0) for f in range(1, 6)])
    # tracked in 1, 2, missed in 3, tracked in 4; frame 5 box far away (FP + FN)
    pred = _mot([(1, 3, 0), (2, 3, 0), (4, 3, 0), (5, 3, 200)])
    c = clear_mot(gt, pred)
    assert c.fragmentations == 1
    assert c.fn == 2 and c.fp == 1 and c.id_switches == 0


def test_mot_roundtrip(tmp_path: Path) -> None:
    gt = _mot([(1, 1, 0), (2, 1, 5)])
    path = save_mot(gt, tmp_path / "x.txt")
    back = load_mot(path)
    assert back.frames.tolist() == [1, 2] and back.ids.tolist() == [1, 1]
    np.testing.assert_allclose(back.boxes, gt.boxes)


def test_long_term_reid_after_absence() -> None:
    # fps 1: GT 1 visible frames 1-2, absent 3-9, back 10-11 (gap 8 s > 5 s)
    gt = _mot([(1, 1, 0), (2, 1, 0), (10, 1, 0), (11, 1, 0)])
    same = _mot([(1, 5, 0), (2, 5, 0), (10, 5, 0), (11, 5, 0)])
    differ = _mot([(1, 5, 0), (2, 5, 0), (10, 6, 0), (11, 6, 0)])
    ok = long_term_identity([Session("s", gt, same, fps=1.0)], gap_s=5.0)
    assert ok.num_reentries == 1 and ok.reid_after_absence_rate == 1.0
    bad = long_term_identity([Session("s", gt, differ, fps=1.0)], gap_s=5.0)
    assert bad.reid_after_absence_rate == 0.0
    assert bad.within_session_rate == 0.0 and bad.cross_session_rate is None
    # a short gap is not a re-entry
    short = long_term_identity([Session("s", gt, differ, fps=1.0)], gap_s=10.0)
    assert short.num_reentries == 0


def test_long_term_cross_session_and_false_merge() -> None:
    s1 = Session("day1", _mot([(1, 1, 0), (1, 2, 50)]), _mot([(1, 100, 0), (1, 200, 50)]), fps=1.0)
    # day 2: GT 1 re-identified as 100, GT 2 wrongly given 100 too (false merge)
    s2 = Session("day2", _mot([(1, 1, 0), (1, 2, 50)]), _mot([(1, 100, 0), (1, 100, 50)]), fps=1.0)
    r = long_term_identity([s1, s2])
    assert r.num_reentries == 2 and r.num_evaluable == 2
    assert r.num_reidentified == 1 and r.cross_session_rate == 0.5
    assert r.num_pred_gids == 2 and r.num_merged_gids == 1
    assert r.false_merge_rate == 0.5 and r.num_merged_gt_pairs == 1
    gt_all, _ = concat_sessions([s1, s2])
    assert gt_all.frames.tolist() == [1, 1, 2, 2]


def test_long_term_unmatched_visit_not_evaluable() -> None:
    gt = _mot([(1, 1, 0), (10, 1, 0)])
    pred = _mot([(1, 5, 0)])
    r = long_term_identity([Session("s", gt, pred, fps=1.0)], gap_s=1.0)
    assert r.num_reentries == 1 and r.num_evaluable == 0


def test_landmark_metrics() -> None:
    gt = {"a": [0.0, 0.0, 0.0], "b": [10.0, 0.0, 0.0], "c": [1.5, 0.0, 0.0]}
    obs = [
        LandmarkObservation("L1", 0.0, gt_id="a", pass_id=0),
        LandmarkObservation("L1", 100.0, gt_id="a", pass_id=1),
        LandmarkObservation("L2", 0.0, gt_id="b", pass_id=0),
        LandmarkObservation("L3", 100.0, position=np.array([10.2, 0.0, 0.0]), pass_id=1),
        LandmarkObservation("L1", 0.0, gt_id="c", pass_id=0),  # merged with a (1.5 m away)
        LandmarkObservation("X", 0.0, position=np.array([50.0, 0.0, 0.0])),  # clutter
    ]
    r = landmark_metrics(gt, obs, max_assoc_dist_m=1.0, merge_distance_m=1.0)
    assert r.num_unassigned == 1
    assert r.num_revisits == 2 and r.num_consistent_revisits == 1
    assert r.revisit_consistency == 0.5
    assert r.num_gids == 3 and r.num_merged_gids == 1
    assert r.wrong_merge_rate == pytest.approx(1 / 3)
    assert r.merges_beyond_distance == 1
    assert r.mean_gids_per_landmark == pytest.approx(4 / 3)
