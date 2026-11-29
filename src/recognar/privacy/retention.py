"""Retention policy: forget non-enrolled identities that have not been seen for a while.

Works against the ``Gallery`` protocol, so it applies to any gallery implementation.
Enrolled identities (named by the client) are never purged automatically.
"""

from __future__ import annotations

from recognar.core.config import GalleryConfig
from recognar.core.interfaces import Gallery
from recognar.core.types import Domain

SECONDS_PER_DAY = 86_400.0


def stale_identities(
    gallery: Gallery,
    now: float,
    retention_days: float,
    domain: Domain | None = None,
) -> list[str]:
    """Gids of non-enrolled identities whose ``last_seen`` is older than the window.

    ``now`` must be on the same clock as the timestamps passed to the gallery.
    """
    if retention_days <= 0:
        raise ValueError("retention_days must be positive")
    cutoff = now - retention_days * SECONDS_PER_DAY
    return [rec.gid for rec in gallery.list(domain) if not rec.enrolled and rec.last_seen < cutoff]


def purge_stale(
    gallery: Gallery,
    now: float,
    retention_days: float,
    domain: Domain | None = None,
) -> list[str]:
    """Delete every stale identity (see :func:`stale_identities`); returns the gids."""
    gids = stale_identities(gallery, now, retention_days, domain)
    for gid in gids:
        gallery.delete(gid)
    return gids


def apply_retention(gallery: Gallery, config: GalleryConfig, now: float) -> list[str]:
    """Apply ``config.retention_days``; no-op (returns ``[]``) when it is None."""
    if config.retention_days is None:
        return []
    return purge_stale(gallery, now, float(config.retention_days))
