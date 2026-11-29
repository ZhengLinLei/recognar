from __future__ import annotations

import itertools
import math

import numpy as np

from recognar.spatial.assignment import linear_assignment


def brute(cost: np.ndarray) -> float:
    n, m = cost.shape
    best = math.inf
    if n <= m:
        for cols in itertools.permutations(range(m), n):
            best = min(best, sum(cost[i, c] for i, c in enumerate(cols)))
    else:
        for rows in itertools.permutations(range(n), m):
            best = min(best, sum(cost[r, j] for j, r in enumerate(rows)))
    return best


def test_matches_brute_force_on_random_matrices() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        n, m = rng.integers(1, 5, size=2)
        cost = rng.random((n, m))
        pairs = linear_assignment(cost)
        assert len(pairs) == min(n, m)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})
        assert math.isclose(sum(cost[i, j] for i, j in pairs), brute(cost))


def test_greedy_would_be_wrong() -> None:
    cost = np.array([[0.1, 0.2], [0.15, 0.9]])
    assert linear_assignment(cost) == [(0, 1), (1, 0)]


def test_forbidden_entries_stay_unmatched() -> None:
    cost = np.array([[0.1, math.inf], [0.2, math.inf]])
    assert linear_assignment(cost) == [(0, 0)]
    assert linear_assignment(np.full((2, 2), math.inf)) == []
    assert linear_assignment(np.zeros((0, 3))) == []
    assert linear_assignment(np.array([[0.5, 2.0]]), max_cost=1.0) == [(0, 0)]
