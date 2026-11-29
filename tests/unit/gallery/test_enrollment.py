from __future__ import annotations

from collections.abc import Callable

import pytest

from fakes import InMemoryGallery
from recognar.core.types import Domain, Embedding
from recognar.gallery import SqliteGallery, add_enrollment_samples, enroll

MakeEmb = Callable[..., Embedding]


def test_enroll_creates_enrolled_identity(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    photos = [make_emb(i, quality=0.9) for i in range(3)]
    gid = enroll(gallery, photos, Domain.PERSON, "Jack", timestamp=4.0)
    rec = gallery.get(gid)
    assert rec is not None
    assert (rec.label, rec.enrolled, rec.domain, rec.num_prototypes) == (
        "Jack",
        True,
        Domain.PERSON,
        3,
    )
    assert gallery.query(make_emb(1))[0].gid == gid


def test_enroll_rejects_bad_input(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    with pytest.raises(ValueError, match="label"):
        enroll(gallery, [make_emb(1)], Domain.PERSON, "")
    with pytest.raises(ValueError, match="at least one"):
        enroll(gallery, [], Domain.PERSON, "Jack")
    with pytest.raises(ValueError, match="min_quality"):
        enroll(gallery, [make_emb(1, quality=0.1)], Domain.PERSON, "Jack")
    assert gallery.list() == []


def test_enroll_rolls_back_on_error(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    with pytest.raises(ValueError, match="dim"):
        enroll(gallery, [make_emb(1, dim=16), make_emb(2, dim=8)], Domain.PERSON, "Jack")
    assert gallery.list() == []
    assert gallery.index_size() == 0


def test_enroll_works_with_any_gallery(make_emb: MakeEmb) -> None:
    g = InMemoryGallery()
    gid = enroll(g, [make_emb(1)], Domain.PET, "Rex")
    rec = g.get(gid)
    assert rec is not None and rec.enrolled and rec.label == "Rex"


def test_add_enrollment_samples(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gid = gallery.create_identity(Domain.PERSON, 0.0)
    add_enrollment_samples(gallery, gid, [make_emb(5), make_emb(6)])
    rec = gallery.get(gid)
    assert rec is not None and rec.enrolled and rec.num_prototypes == 2
    with pytest.raises(KeyError):
        add_enrollment_samples(gallery, "per-nope", [make_emb(1)])
