"""The in-memory fakes must satisfy the protocols, and behave as the contracts describe."""

from __future__ import annotations

import numpy as np
import pytest

from fakes import (
    InMemoryGallery,
    InMemoryLandmarkMap,
    ListFrameSource,
    ListSink,
    RandomEmbedder,
    ScriptedDetector,
    StaticPoseSource,
)
from recognar.core import ids
from recognar.core.interfaces import (
    Detector,
    Embedder,
    FrameSource,
    Gallery,
    LandmarkMap,
    OutputSink,
    PoseSource,
)
from recognar.core.types import Detection, Domain, Embedding, Frame, LandmarkState, Modality


@pytest.mark.parametrize(
    ("obj", "proto"),
    [
        (ListFrameSource([]), FrameSource),
        (StaticPoseSource(), PoseSource),
        (ScriptedDetector({}, ["person"]), Detector),
        (RandomEmbedder(), Embedder),
        (InMemoryGallery(), Gallery),
        (InMemoryLandmarkMap({}), LandmarkMap),
        (ListSink(), OutputSink),
    ],
)
def test_fakes_satisfy_protocols(obj: object, proto: type) -> None:
    assert isinstance(obj, proto)


def test_gallery_query_returns_same_identity() -> None:
    gallery = InMemoryGallery()
    emb = Embedding.from_raw([1.0, 0.0, 0.0], "m@1", Modality.FACE)
    other = Embedding.from_raw([0.0, 1.0, 0.0], "m@1", Modality.FACE)
    jack = gallery.create_identity(Domain.PET, 0.0, label="Jack", enrolled=True)
    rex = gallery.create_identity(Domain.PET, 0.0)
    gallery.add(jack, emb, 1.0)
    gallery.add(rex, other, 1.0)

    best = gallery.query(Embedding.from_raw([0.9, 0.1, 0.0], "m@1", Modality.FACE))[0]
    assert best.gid == jack
    assert gallery.query(emb, domain=Domain.PERSON) == []

    gallery.delete(jack)
    assert gallery.get(jack) is None
    assert all(m.gid != jack for m in gallery.query(emb))


def test_landmark_map_reuses_gid_within_radius() -> None:
    lmap = InMemoryLandmarkMap({"traffic light": 2.0})
    gid = lmap.upsert("traffic light", np.array([10.0, 0.0, 3.0]), 0.0)
    match = lmap.associate("traffic light", np.array([10.5, 0.5, 3.0]))
    assert match is not None and match.gid == gid
    assert lmap.associate("traffic light", np.array([20.0, 0.0, 3.0])) is None
    assert lmap.associate("stop sign", np.array([10.0, 0.0, 3.0])) is None

    assert lmap.upsert("traffic light", np.array([11.0, 0.0, 3.0]), 1.0, gid=gid) == gid
    lm = lmap.get(gid)
    assert lm is not None and lm.num_observations == 2
    np.testing.assert_allclose(lm.position, [10.5, 0.0, 3.0])

    lmap.set_state(gid, LandmarkState.GONE, 2.0)
    assert lmap.get(gid).state is LandmarkState.GONE  # type: ignore[union-attr]


def test_random_embedder_is_stable_per_track(frame: Frame) -> None:
    emb = RandomEmbedder()
    det = Detection(bbox_xyxy=np.array([0.0, 0.0, 10.0, 10.0]), cls="dog", score=0.9, track_id=7)
    no_track = Detection(bbox_xyxy=np.array([0.0, 0.0, 10.0, 10.0]), cls="dog", score=0.9)
    a, none = emb.embed(frame, [det, no_track])
    (b,) = emb.embed(frame, [det])
    assert none is None
    assert a is not None and b is not None
    assert a.similarity(b) == pytest.approx(1.0)


def test_gid_format() -> None:
    person = ids.new_gid(Domain.PERSON)
    landmark = ids.new_landmark_gid()
    assert person.startswith("per-") and ids.is_valid_gid(person)
    assert landmark.startswith("lmk-") and ids.is_valid_gid(landmark)
    assert person != ids.new_gid(Domain.PERSON)
    assert not ids.is_valid_gid("per-123")
