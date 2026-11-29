from __future__ import annotations

from pathlib import Path

import pytest

from fakes import InMemoryGallery
from recognar.core.config import GalleryConfig
from recognar.core.types import Domain
from recognar.gallery import SqliteGallery
from recognar.privacy import apply_retention, purge_stale, stale_identities

DAY = 86_400.0


def _populate(g: InMemoryGallery | SqliteGallery) -> dict[str, str]:
    ids = {
        "old": g.create_identity(Domain.PERSON, 0.0),
        "old_enrolled": g.create_identity(Domain.PERSON, 0.0, label="Jack", enrolled=True),
        "old_pet": g.create_identity(Domain.PET, 0.0),
        "recent": g.create_identity(Domain.PERSON, 0.0),
    }
    g.update(ids["recent"], last_seen=9 * DAY)
    return ids


def test_purge_stale_spares_enrolled_and_recent(tmp_path: Path) -> None:
    with SqliteGallery(GalleryConfig(path=tmp_path / "r.db")) as g:
        ids = _populate(g)
        now = 10 * DAY
        assert set(stale_identities(g, now, 7)) == {ids["old"], ids["old_pet"]}
        assert purge_stale(g, now, 7, domain=Domain.PET) == [ids["old_pet"]]
        assert purge_stale(g, now, 7) == [ids["old"]]
        assert {r.gid for r in g.list()} == {ids["old_enrolled"], ids["recent"]}


def test_apply_retention_from_config() -> None:
    g = InMemoryGallery()
    ids = _populate(g)
    assert apply_retention(g, GalleryConfig(retention_days=None), 100 * DAY) == []
    removed = apply_retention(g, GalleryConfig(retention_days=5), 10 * DAY)
    assert set(removed) == {ids["old"], ids["old_pet"]}


def test_retention_days_must_be_positive() -> None:
    with pytest.raises(ValueError):
        stale_identities(InMemoryGallery(), 0.0, 0)
