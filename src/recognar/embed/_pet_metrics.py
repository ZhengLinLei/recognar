"""Re-identification metrics and folder datasets for the pet evaluation scripts.

Lives in the package (not only in ``eval/pet/``) so it is type-checked and unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True, slots=True)
class ReidMetrics:
    rank1: float
    rank5: float
    mAP: float
    num_queries: int


def list_identity_folder(root: str | Path, min_images: int = 2) -> list[tuple[Path, str]]:
    """``root/<identity>/*.jpg`` -> sorted ``(image_path, identity)`` pairs.

    Identities with fewer than ``min_images`` images are dropped (they cannot be queried).
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    items: list[tuple[Path, str]] = []
    for ident_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = sorted(
            p for p in ident_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(imgs) >= min_images:
            items.extend((p, ident_dir.name) for p in imgs)
    return items


def reid_metrics(
    query: npt.NDArray[np.float32],
    query_ids: npt.ArrayLike,
    gallery: npt.NDArray[np.float32] | None = None,
    gallery_ids: npt.ArrayLike | None = None,
) -> ReidMetrics:
    """Rank-1, rank-5 and mAP with cosine similarity on L2-normalised features.

    Without a gallery, every sample queries all *other* samples (leave-one-out). Queries
    whose identity has no positive in the gallery are skipped.
    """
    q = np.asarray(query, dtype=np.float32)
    qid = np.asarray(query_ids)
    leave_one_out = gallery is None
    g = q if gallery is None else np.asarray(gallery, dtype=np.float32)
    gid = qid if gallery_ids is None else np.asarray(gallery_ids)
    if len(q) != len(qid) or len(g) != len(gid):
        raise ValueError("features and ids must have the same length")
    sims = q @ g.T
    if leave_one_out:
        np.fill_diagonal(sims, -np.inf)

    r1 = r5 = 0
    aps: list[float] = []
    for i in range(len(q)):
        valid = np.isfinite(sims[i])
        order = np.argsort(-sims[i][valid], kind="stable")
        matches = (gid[valid] == qid[i])[order]
        n_pos = int(matches.sum())
        if n_pos == 0:
            continue
        r1 += bool(matches[0])
        r5 += bool(matches[:5].any())
        hits = np.cumsum(matches)
        precision_at_hits = hits[matches] / (np.flatnonzero(matches) + 1.0)
        aps.append(float(precision_at_hits.mean()))
    n = len(aps)
    if n == 0:
        return ReidMetrics(0.0, 0.0, 0.0, 0)
    return ReidMetrics(r1 / n, r5 / n, float(np.mean(aps)), n)
