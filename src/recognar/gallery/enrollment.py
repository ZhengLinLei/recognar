"""Enrolment: register a named identity from several reference embeddings.

Typical use: the client provides a few photos of "Jack", an embedder turns each face /
body crop into an ``Embedding`` and :func:`enroll` stores them as the prototypes of a new
enrolled identity. Only embeddings are stored, never the photos.
"""

from __future__ import annotations

from collections.abc import Sequence

from recognar.core.interfaces import Gallery
from recognar.core.types import Domain, Embedding


def enroll(
    gallery: Gallery,
    embeddings: Sequence[Embedding],
    domain: Domain,
    label: str,
    timestamp: float = 0.0,
) -> str:
    """Create an enrolled identity labelled ``label`` from ``embeddings``; returns its gid.

    The samples go through the gallery's normal ``add`` policy, so low-quality samples
    are rejected and near-duplicates may be folded. Raises ``ValueError`` if no
    embedding is given or none reaches the gallery's ``min_quality`` (when the gallery
    exposes it), in which case no identity is left behind.
    """
    if not label:
        raise ValueError("enrolment needs a non-empty label")
    if not embeddings:
        raise ValueError("enrolment needs at least one embedding")
    min_quality = _min_quality(gallery)
    if min_quality is not None and all(e.quality < min_quality for e in embeddings):
        raise ValueError(f"no enrolment embedding reaches the gallery's min_quality={min_quality}")
    gid = gallery.create_identity(domain, timestamp, label=label, enrolled=True)
    try:
        for emb in embeddings:
            gallery.add(gid, emb, timestamp)
    except BaseException:
        gallery.delete(gid)
        raise
    return gid


def add_enrollment_samples(
    gallery: Gallery, gid: str, embeddings: Sequence[Embedding], timestamp: float = 0.0
) -> None:
    """Add more reference embeddings to an existing identity and mark it enrolled."""
    if gallery.get(gid) is None:
        raise KeyError(f"unknown identity {gid!r}")
    for emb in embeddings:
        gallery.add(gid, emb, timestamp)
    gallery.update(gid, enrolled=True)


def _min_quality(gallery: Gallery) -> float | None:
    config = getattr(gallery, "config", None)
    value = getattr(config, "min_quality", None)
    return float(value) if isinstance(value, int | float) else None
