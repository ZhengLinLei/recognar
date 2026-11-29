from __future__ import annotations

import itertools

import numpy as np
import pytest
from eval.metrics.assignment import iou_matrix, linear_sum_assignment
from eval.metrics.reid import (
    evaluate_closed_set_scores,
    evaluate_verification,
    far_frr,
    open_set_identification,
    pair_scores,
    select_resolver_thresholds,
    tar_at_far,
    threshold_at_far,
)


def test_cmc_and_map_hand_computed() -> None:
    # query 0 (label 1): ranking by score = g0(1), g1(2), g2(1) -> hits at ranks 1, 3
    #   AP = (1/1 + 2/3) / 2 = 5/6
    # query 1 (label 2): ranking = g2(1), g0(1), g1(2) -> hit at rank 3, AP = 1/3
    scores = np.array([[0.9, 0.8, 0.1], [0.5, 0.2, 0.7]])
    res = evaluate_closed_set_scores(scores, [1, 2], [1, 2, 1], ranks=(1, 2, 3))
    assert res.cmc == {1: 0.5, 2: 0.5, 3: 1.0}
    assert res.mAP == pytest.approx((5 / 6 + 1 / 3) / 2)
    assert res.num_queries == 2


def test_market_protocol_ignores_same_camera_and_junk() -> None:
    # gallery 0 is the same id + same camera -> ignored; gallery 1 is junk (-1) -> ignored
    scores = np.array([[0.9, 0.8, 0.5, 0.3]])
    res = evaluate_closed_set_scores(
        scores,
        query_labels=[7],
        gallery_labels=[7, -1, 3, 7],
        query_cams=[1],
        gallery_cams=[1, 2, 2, 2],
        ranks=(1, 2),
    )
    # remaining ranking: g2 (3), g3 (7) -> first hit at rank 2, AP = 1/2
    assert res.cmc == {1: 0.0, 2: 1.0}
    assert res.mAP == pytest.approx(0.5)


def test_query_without_match_is_skipped() -> None:
    res = evaluate_closed_set_scores(np.array([[0.5]]), [1], [2])
    assert res.num_skipped == 1 and res.num_queries == 0


def test_far_frr_and_threshold_at_far() -> None:
    genuine = np.array([0.9, 0.8, 0.7, 0.4])
    impostor = np.array([0.1, 0.2, 0.3, 0.5, 0.6])
    far, frr = far_frr(genuine, impostor, [0.5, 0.65])
    assert far.tolist() == [0.4, 0.0]  # 0.5 and 0.6 accepted at t=0.5
    assert frr.tolist() == [0.25, 0.25]
    t = threshold_at_far(impostor, 0.2)  # one false accept allowed -> just above 0.5
    assert 0.5 < t <= 0.5 + 1e-12
    assert tar_at_far(genuine, impostor, 0.0) == pytest.approx(0.75)  # t just above 0.6
    v = evaluate_verification(genuine, impostor, fars=(0.2,))
    assert v.num_genuine == 4 and v.num_impostor == 5
    assert v.tar_at_far[0.2] == pytest.approx(0.75)


def test_pair_scores_split() -> None:
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    gen, imp = pair_scores(emb, [0, 0, 1])
    assert gen.tolist() == [1.0]
    assert sorted(imp.tolist()) == [0.0, 0.0]


def test_open_set_dir_at_far() -> None:
    gallery = np.eye(3)
    g_labels = np.array([10, 20, 30])
    probes = np.array(
        [
            [0.9, 0.1, 0.0],  # mated 10, correct, high score
            [0.0, 0.6, 0.8],  # mated 20, wrong (30 wins)
            [0.1, 0.0, 0.3],  # non-mated, weak top score (normalised: ~0.95 on 30)
            [0.5, 0.5, 0.0],  # non-mated, top ~0.707
        ]
    )
    res = open_set_identification(probes, [10, 20, 99, 98], gallery, g_labels)
    assert res.mated_correct.tolist() == [True, False]
    assert res.rank1_closed == 0.5
    # FAR=0 threshold sits just above the best non-mated score (~0.949) -> the mated
    # probe (0.994) still passes: DIR = 1/2
    assert res.dir_at_far(0.0) == pytest.approx(0.5)
    dir_, far = res.dir_far([0.0, 1.1])
    assert dir_.tolist() == [0.5, 0.0]
    assert far.tolist() == [1.0, 0.0]


def test_select_resolver_thresholds() -> None:
    genuine = np.linspace(0.6, 1.0, 100)
    impostor = np.linspace(0.0, 0.5, 100)
    th = select_resolver_thresholds(genuine, impostor, target_far=0.01, target_frr=0.01)
    assert th.far_at_accept <= 0.01
    assert th.frr_at_reject <= 0.01
    assert 0.0 <= th.reject_threshold <= th.accept_threshold <= 1.0
    assert 0.49 < th.accept_threshold < 0.51


def test_hungarian_fallback_matches_bruteforce() -> None:
    rng = np.random.default_rng(0)
    for shape in [(3, 3), (2, 4), (4, 2), (1, 1)]:
        cost = rng.random(shape)
        r, c = linear_sum_assignment(cost, use_scipy=False)
        n = min(shape)
        best = min(
            sum(cost[i, j] for i, j in zip(rows, cols, strict=True))
            for rows in itertools.combinations(range(shape[0]), n)
            for cols in itertools.permutations(range(shape[1]), n)
        )
        assert len(r) == n
        assert cost[r, c].sum() == pytest.approx(best)
        rm, cm = linear_sum_assignment(cost, maximize=True, use_scipy=False)
        assert len(set(rm.tolist())) == n and len(set(cm.tolist())) == n


def test_iou_matrix() -> None:
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert iou[0].tolist() == pytest.approx([1.0, 1 / 3, 0.0])
