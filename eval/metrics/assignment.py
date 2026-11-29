"""Linear assignment (Hungarian) and box IoU helpers shared by the tracking metrics.

``scipy.optimize.linear_sum_assignment`` is used when SciPy is installed (``eval`` extra);
otherwise a small pure-numpy Kuhn-Munkres (shortest augmenting path, O(n^2 m)) is used, so
the metrics run with Recognar's core dependencies only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


def _lsa_numpy(cost: FloatArray) -> tuple[IntArray, IntArray]:
    """Minimum-cost assignment for a rectangular matrix with ``rows <= cols``."""
    n, m = cost.shape
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)  # p[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            free = ~used[1:]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0 != 0:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
    cols = np.nonzero(p[1:])[0]
    rows = p[1:][cols] - 1
    order = np.argsort(rows)
    return rows[order].astype(np.int64), cols[order].astype(np.int64)


def linear_sum_assignment(
    cost: npt.ArrayLike, maximize: bool = False, use_scipy: bool = True
) -> tuple[IntArray, IntArray]:
    """Optimal assignment ``(row_ind, col_ind)``, rows sorted ascending (SciPy semantics)."""
    mat = np.asarray(cost, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("cost matrix must be 2-D")
    if mat.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy()
    if not np.all(np.isfinite(mat)):
        raise ValueError("cost matrix must be finite")
    if use_scipy:
        try:
            from scipy.optimize import (  # noqa: PLC0415  (optional dependency)
                linear_sum_assignment as scipy_lsa,
            )
        except ImportError:
            pass
        else:
            r: Any
            c: Any
            r, c = scipy_lsa(mat, maximize=maximize)
            return np.asarray(r, dtype=np.int64), np.asarray(c, dtype=np.int64)
    work = -mat if maximize else mat
    if work.shape[0] <= work.shape[1]:
        return _lsa_numpy(work)
    cols, rows = _lsa_numpy(work.T)
    order = np.argsort(rows)
    return rows[order], cols[order]


def iou_matrix(boxes_a: npt.ArrayLike, boxes_b: npt.ArrayLike) -> FloatArray:
    """Pairwise IoU between ``(N, 4)`` and ``(M, 4)`` boxes in ``[x1, y1, x2, y2]``."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    out: FloatArray = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def xywh_to_xyxy(boxes: npt.ArrayLike) -> FloatArray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, 2] += b[:, 0]
    b[:, 3] += b[:, 1]
    return b
