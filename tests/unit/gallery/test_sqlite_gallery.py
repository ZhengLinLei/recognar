from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import GalleryConfig
from recognar.core.ids import is_valid_gid
from recognar.core.interfaces import Gallery
from recognar.core.types import Domain, Embedding, Modality
from recognar.gallery import AddOutcome, SqliteGallery
from recognar.gallery.schema import SCHEMA_VERSION

MakeEmb = Callable[..., Embedding]


def test_implements_gallery_protocol(gallery: SqliteGallery) -> None:
    assert isinstance(gallery, Gallery)


def test_create_get_list(gallery: SqliteGallery) -> None:
    a = gallery.create_identity(Domain.PERSON, 10.0, label="Jack", enrolled=True)
    b = gallery.create_identity(Domain.PET, 11.0, metadata={"color": "brown"})
    assert is_valid_gid(a) and a.startswith("per-")
    assert b.startswith("pet-")
    rec = gallery.get(a)
    assert rec is not None
    assert (rec.domain, rec.created_at, rec.last_seen, rec.label, rec.enrolled) == (
        Domain.PERSON,
        10.0,
        10.0,
        "Jack",
        True,
    )
    assert gallery.get(b) is not None and gallery.get(b).metadata == {"color": "brown"}  # type: ignore[union-attr]
    assert [r.gid for r in gallery.list()] == [a, b]
    assert [r.gid for r in gallery.list(Domain.PET)] == [b]
    assert gallery.get("per-unknown") is None


def test_add_and_query_ranking(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gids = [gallery.create_identity(Domain.PERSON, 0.0) for _ in range(5)]
    for i, gid in enumerate(gids):
        gallery.add(gid, make_emb(i), 1.0 + i)
    matches = gallery.query(make_emb(3), k=3)
    assert matches[0].gid == gids[3]
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)
    assert len(matches) == 3
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)
    rec = gallery.get(gids[4])
    assert rec is not None and rec.last_seen == 5.0 and rec.num_prototypes == 1


def test_query_uses_best_prototype(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gid = gallery.create_identity(Domain.PERSON, 0.0)
    gallery.add(gid, make_emb(1), 0.0)
    gallery.add(gid, make_emb(2), 0.0)
    (match,) = gallery.query(make_emb(2), k=5)
    assert match.gid == gid and match.score == pytest.approx(1.0, abs=1e-5)


def test_query_domain_filter(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    person = gallery.create_identity(Domain.PERSON, 0.0)
    pet = gallery.create_identity(Domain.PET, 0.0)
    gallery.add(person, make_emb(1), 0.0)
    gallery.add(pet, make_emb(1), 0.0)
    assert {m.gid for m in gallery.query(make_emb(1))} == {person, pet}
    assert [m.gid for m in gallery.query(make_emb(1), domain=Domain.PET)] == [pet]
    assert gallery.query(make_emb(1), domain=Domain.OBJECT) == []


def test_query_never_mixes_models(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    a = gallery.create_identity(Domain.PERSON, 0.0)
    b = gallery.create_identity(Domain.PERSON, 0.0)
    gallery.add(a, make_emb(7, model="face@1", modality=Modality.FACE), 0.0)
    gallery.add(b, make_emb(7, model="body@1", modality=Modality.BODY), 0.0)
    face = gallery.query(make_emb(7, model="face@1", modality=Modality.FACE))
    body = gallery.query(make_emb(7, model="body@1", modality=Modality.BODY))
    assert [m.gid for m in face] == [a]
    assert face[0].modality is Modality.FACE
    assert [m.gid for m in body] == [b]
    assert gallery.query(make_emb(7, model="other@1")) == []
    assert gallery.models() == ["body@1", "face@1"]


def test_dimension_mismatch_rejected(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gid = gallery.create_identity(Domain.OBJECT, 0.0)
    gallery.add(gid, make_emb(1, dim=16), 0.0)
    with pytest.raises(ValueError, match="dim"):
        gallery.add(gid, make_emb(1, dim=8), 0.0)
    with pytest.raises(ValueError, match="dim"):
        gallery.query(make_emb(1, dim=8))


def test_add_unknown_gid_raises(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    with pytest.raises(KeyError):
        gallery.add("per-nope", make_emb(1), 0.0)
    with pytest.raises(KeyError):
        gallery.update("per-nope", label="x")


def test_min_quality_rejects_but_updates_last_seen(
    gallery: SqliteGallery, make_emb: MakeEmb
) -> None:
    gid = gallery.create_identity(Domain.PERSON, 0.0)
    assert gallery.add_sample(gid, make_emb(1, quality=0.2), 5.0) is AddOutcome.REJECTED_QUALITY
    rec = gallery.get(gid)
    assert rec is not None and rec.num_prototypes == 0 and rec.last_seen == 5.0
    assert gallery.query(make_emb(1)) == []


def _orthogonal(dim: int, i: int) -> np.ndarray:
    v = np.zeros(dim)
    v[i] = 1.0
    return v


def test_prototype_cap_and_diversity_policy(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gid = gallery.create_identity(Domain.PERSON, 0.0)
    cap = gallery.config.max_prototypes_per_identity  # 4
    # Fill with three orthogonal prototypes and one near-duplicate of axis 0.
    for i in range(cap - 1):
        assert gallery.add_sample(gid, make_emb(_orthogonal(16, i), quality=0.9), 0.0) is (
            AddOutcome.ADDED
        )
    dup = _orthogonal(16, 0) + 0.05 * _orthogonal(16, 1)
    assert gallery.add_sample(gid, make_emb(dup, quality=0.6), 0.0) is AddOutcome.ADDED
    assert len(gallery.prototypes(gid)) == cap

    # A near-duplicate of axis 2 with lower quality is discarded.
    near2 = _orthogonal(16, 2) + 0.01 * _orthogonal(16, 3)
    assert gallery.add_sample(gid, make_emb(near2, quality=0.7), 1.0) is AddOutcome.DISCARDED

    # A novel sample replaces the most redundant prototype (the 0.6-quality duplicate).
    assert gallery.add_sample(gid, make_emb(_orthogonal(16, 5), quality=0.8), 2.0) is (
        AddOutcome.REPLACED
    )
    protos = gallery.prototypes(gid)
    assert len(protos) == cap
    assert all(p.quality != 0.6 for p in protos)
    assert any(p.vector[5] > 0.99 for p in protos)

    # A near-duplicate of axis 2 with higher quality replaces that prototype.
    assert gallery.add_sample(gid, make_emb(near2, quality=1.0), 3.0) is AddOutcome.REPLACED
    protos = gallery.prototypes(gid)
    assert len(protos) == cap
    assert sorted(p.quality for p in protos) == [0.8, 0.9, 0.9, 1.0]
    assert gallery.index_size() == cap


def test_cap_is_per_model(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gid = gallery.create_identity(Domain.PERSON, 0.0)
    for i in range(4):
        gallery.add(gid, make_emb(_orthogonal(16, i), model="a@1"), 0.0)
        gallery.add(gid, make_emb(_orthogonal(16, i), model="b@1"), 0.0)
    assert len(gallery.prototypes(gid, "a@1")) == 4
    assert len(gallery.prototypes(gid, "b@1")) == 4
    rec = gallery.get(gid)
    assert rec is not None and rec.num_prototypes == 8


def test_update(gallery: SqliteGallery) -> None:
    gid = gallery.create_identity(Domain.PERSON, 1.0)
    gallery.update(gid, label="Ana")
    gallery.update(gid, enrolled=True, last_seen=9.0)
    rec = gallery.get(gid)
    assert rec is not None and (rec.label, rec.enrolled, rec.last_seen) == ("Ana", True, 9.0)
    gallery.update(gid)  # no-op
    gallery.set_metadata(gid, {"role": "operator"})
    rec = gallery.get(gid)
    assert rec is not None and rec.metadata == {"role": "operator"} and rec.label == "Ana"


def test_restart_persistence(gallery_config: GalleryConfig, make_emb: MakeEmb) -> None:
    g = SqliteGallery(gallery_config)
    gids = [g.create_identity(Domain.PERSON, float(i), label=f"p{i}") for i in range(6)]
    for i, gid in enumerate(gids):
        g.add(gid, make_emb(i), float(i))
        g.add(gid, make_emb(100 + i), float(i) + 0.5)
    queries = [make_emb(s) for s in (0, 3, 103, 999)]
    before = [g.query(q, k=4) for q in queries]
    records = g.list()
    g.close()

    g2 = SqliteGallery(gallery_config)
    try:
        assert g2.list() == records
        after = [g2.query(q, k=4) for q in queries]
        for b, a in zip(before, after, strict=True):
            assert [m.gid for m in a] == [m.gid for m in b]
            assert [m.score for m in a] == pytest.approx([m.score for m in b], abs=1e-6)
    finally:
        g2.close()


def _raw_db_bytes(path: Path) -> bytes:
    data = b""
    for suffix in ("", "-wal", "-journal"):
        p = Path(str(path) + suffix)
        if p.exists():
            data += p.read_bytes()
    return data


def test_delete_erases_everything(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    keep = gallery.create_identity(Domain.PERSON, 0.0)
    gone = gallery.create_identity(Domain.PERSON, 0.0, label="Erase-Me")
    gallery.add(keep, make_emb(1), 0.0)
    secret = make_emb(2)
    gallery.add(gone, secret, 0.0)
    gallery.add(gone, make_emb(3, model="other@1"), 0.0)
    secret_bytes = secret.vector.astype("<f4").tobytes()
    assert secret_bytes in _raw_db_bytes(gallery.path)

    gallery.delete(gone)

    assert gallery.get(gone) is None
    assert gone not in {r.gid for r in gallery.list()}
    assert not gallery.index_contains(gone)
    assert gallery.index_size() == 1
    assert gallery.models() == ["m@1"]
    assert all(m.gid != gone for m in gallery.query(secret, k=10))
    with sqlite3.connect(gallery.path) as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM prototypes WHERE gid=?", (gone,)).fetchone()[0] == 0
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM identities WHERE gid=?", (gone,)).fetchone()[0] == 0
        )
    raw = _raw_db_bytes(gallery.path)
    assert secret_bytes not in raw
    assert gone.encode() not in raw
    assert b"Erase-Me" not in raw
    gallery.delete(gone)  # idempotent


def test_merge(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    keep = gallery.create_identity(Domain.PERSON, 10.0, metadata={"a": "keep"})
    drop = gallery.create_identity(
        Domain.PERSON, 5.0, label="Jack", enrolled=True, metadata={"a": "drop", "b": "drop"}
    )
    gallery.update(keep, last_seen=20.0)
    gallery.update(drop, last_seen=30.0)
    gallery.add(keep, make_emb(_orthogonal(16, 0)), 0.0)
    gallery.add(drop, make_emb(_orthogonal(16, 1)), 0.0)
    gallery.add(drop, make_emb(_orthogonal(16, 2), model="face@1"), 0.0)

    gallery.merge(keep, drop)

    assert gallery.get(drop) is None
    assert not gallery.index_contains(drop)
    rec = gallery.get(keep)
    assert rec is not None
    assert (rec.created_at, rec.last_seen, rec.label, rec.enrolled) == (5.0, 30.0, "Jack", True)
    assert rec.metadata == {"a": "keep", "b": "drop"}
    assert rec.num_prototypes == 3
    (m,) = gallery.query(make_emb(_orthogonal(16, 1)))
    assert m.gid == keep and m.score == pytest.approx(1.0)
    assert gallery.query(make_emb(_orthogonal(16, 2), model="face@1"))[0].gid == keep


def test_merge_keeps_existing_label_and_prunes(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    keep = gallery.create_identity(Domain.PERSON, 0.0, label="Ana")
    drop = gallery.create_identity(Domain.PERSON, 0.0, label="Other")
    for i in range(4):
        gallery.add(keep, make_emb(_orthogonal(16, i)), 0.0)
        gallery.add(drop, make_emb(_orthogonal(16, 4 + i)), 0.0)
    gallery.merge(keep, drop)
    rec = gallery.get(keep)
    assert rec is not None and rec.label == "Ana" and rec.num_prototypes == 4
    assert gallery.index_size() == 4


def test_merge_errors(gallery: SqliteGallery) -> None:
    a = gallery.create_identity(Domain.PERSON, 0.0)
    b = gallery.create_identity(Domain.PET, 0.0)
    with pytest.raises(ValueError):
        gallery.merge(a, a)
    with pytest.raises(ValueError, match="cannot merge"):
        gallery.merge(a, b)
    with pytest.raises(KeyError):
        gallery.merge(a, "per-nope")


def test_schema_version_recorded(gallery: SqliteGallery) -> None:
    with sqlite3.connect(gallery.path) as conn:
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations")]
    assert versions == list(range(1, SCHEMA_VERSION + 1))


def test_newer_schema_refused(gallery_config: GalleryConfig) -> None:
    SqliteGallery(gallery_config).close()
    with sqlite3.connect(gallery_config.path) as conn:
        conn.execute("INSERT INTO schema_migrations VALUES (999, 0)")
    with pytest.raises(RuntimeError, match="newer"):
        SqliteGallery(gallery_config)


def test_store_images_not_supported(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="store_images"):
        SqliteGallery(GalleryConfig(path=tmp_path / "x.db", store_images=True))


def test_in_memory_and_path_override(tmp_path: Path, make_emb: MakeEmb) -> None:
    with SqliteGallery(path=":memory:") as g:
        gid = g.create_identity(Domain.OBJECT, 0.0)
        g.add(gid, make_emb(1), 0.0)
        assert g.query(make_emb(1))[0].gid == gid
    with SqliteGallery(GalleryConfig(), path=tmp_path / "sub" / "g.db") as g:
        assert g.path == tmp_path / "sub" / "g.db"
        assert g.path.exists()


def test_closed_gallery_raises(gallery_config: GalleryConfig, make_emb: MakeEmb) -> None:
    g = SqliteGallery(gallery_config)
    g.close()
    g.close()
    with pytest.raises(RuntimeError, match="closed"):
        g.query(make_emb(1))


def test_concurrent_writers_and_readers(gallery: SqliteGallery, make_emb: MakeEmb) -> None:
    gids = [gallery.create_identity(Domain.PERSON, 0.0) for _ in range(8)]
    errors: list[BaseException] = []

    def writer(t: int) -> None:
        try:
            for j in range(20):
                gallery.add(gids[t], make_emb(t * 1000 + j), float(j))
                gallery.query(make_emb(j), k=3)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    for gid in gids:
        rec = gallery.get(gid)
        assert rec is not None and rec.num_prototypes == 4
    assert gallery.index_size() == 32
