"""Optimal rectangular assignment (Hungarian / Kuhn-Munkres), numpy only.

The matrices in Recognar are tiny (detections of one class in one frame x nearby
landmarks), so an O(n^2 m) pure-Python solver is plenty and avoids a scipy dependency.
"""

from __future__ import annotations

import math

import numpy as np

from recognar.core.types import FloatArray


def linear_assignment(cost: FloatArray, max_cost: float = math.inf) -> list[tuple[int, int]]:
    """Minimum-cost one-to-one matching of rows to columns.

    Entries that are non-finite or greater than ``max_cost`` are forbidden. Returns the
    ``(row, col)`` pairs of the optimal matching restricted to allowed entries (rows or
    columns may stay unmatched). Equivalent to ``scipy.optimize.linear_sum_assignment``
    with forbidden pairs removed afterwards.
    """
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("cost must be 2-D")
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return []
    allowed = np.isfinite(c) & (c <= max_cost)
    if not allowed.any():
        return []
    # Forbidden entries get a cost larger than any feasible full matching, so the solver
    # only uses them when it must; they are filtered out afterwards.
    finite_max = float(np.max(np.abs(c[allowed])))
    big = (finite_max + 1.0) * (min(n_rows, n_cols) + 1)
    work = np.where(allowed, c, big)
    transposed = n_rows > n_cols
    if transposed:
        work = work.T
    pairs = _hungarian(work)
    if transposed:
        pairs = [(j, i) for i, j in pairs]
    return sorted((i, j) for i, j in pairs if allowed[i, j])


def _hungarian(a: FloatArray) -> list[tuple[int, int]]:
    """Classic potentials-based Hungarian algorithm for ``n <= m`` (all rows matched)."""
    n, m = a.shape
    inf = math.inf
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)  # p[j]: row matched to column j (1-based, 0 = none)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = float(a[i0 - 1, j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
