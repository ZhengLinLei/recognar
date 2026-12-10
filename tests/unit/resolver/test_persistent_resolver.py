"""PersistentResolver behaviour with in-memory stores and a controllable embedder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from fakes import InMemoryGallery
from recognar.core.config import (
    ClassPolicy,
    EmbedderConfig,
    RecognarConfig,
    ResolverConfig,
    ScoreCalibration,
    SpatialConfig,
)
from recognar.core.interfaces import Embedder, IdentityResolver
from recognar.core.types import (
    CameraIntrinsics,
    Detection,
    Domain,
    Embedding,
    EventType,
    Frame,
    IdentityObservation,
    Mobility,
    Modality,
    Pose,
)
from recognar.resolver.builder import build_resolver
from recognar.resolver.identity_resolver import PersistentResolver, _covered_fraction
from recognar.resolver.passthrough import TrackIdResolver
from recognar.spatial.landmark_map import SqliteLandmarkMap

DIM = 32


def appearance(code: int, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    base = np.random.default_rng(code).standard_normal(DIM)
    if noise:
        base = base + noise * np.random.default_rng(seed).standard_normal(DIM)
    return base


class CodeEmbedder:
    """Appearance comes from ``int(bbox x1) // 1000``: tests choose who a detection is."""

    def __init__(self, modality: Modality = Modality.GENERIC, noise: float = 0.05) -> None:
        self._modality = modality
        self.noise = noise
        self.calls = 0

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def model_name(self) -> str:
        return f"code@{self._modality.value}"

    def supports(self, cls: str) -> bool:
        return cls in {"person", "dog"}

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        self.calls += 1
        out: list[Embedding | None] = []
        for det in detections:
            code = int(det.bbox_xyxy[0]) // 1000
            vec = appearance(code, self.noise, seed=int(frame.timestamp * 1000) + code)
            out.append(Embedding.from_raw(vec, self.model_name, self._modality, quality=0.9))
        return out


def frame(t: float, camera: str = "cam0", **kw: object) -> Frame:
    return Frame(image=np.zeros((10, 10, 3), np.uint8), timestamp=t, camera_id=camera, **kw)  # type: ignore[arg-type]


def det(code: int, track: int, cls: str = "person", y: float = 0.0) -> Detection:
    x = 1000.0 * code + track
    return Detection(np.array([x, y, x + 10, y + 20.0]), cls, 0.9, track_id=track)


def config(**resolver: object) -> RecognarConfig:
    return RecognarConfig(
        classes={
            "person": ClassPolicy(
                mobility=Mobility.DYNAMIC, domain=Domain.PERSON, modalities=(Modality.GENERIC,)
            )
        },
        resolver=ResolverConfig(**{"reverify_every_n_frames": 5, **resolver}),  # type: ignore[arg-type]
    )


def run(
    resolver: IdentityResolver, script: list[tuple[float, list[Detection]]]
) -> list[list[IdentityObservation]]:
    return [resolver.resolve(frame(t), None, dets).observations for t, dets in script]


def gids(per_frame: list[list[IdentityObservation]]) -> list[set[str]]:
    return [{o.gid for o in obs} for obs in per_frame]


Script = list[tuple[float, list[Detection]]]


def track_script(code: int, track: int, start: float, n: int) -> Script:
    return [(start + 0.1 * k, [det(code, track)]) for k in range(n)]


@pytest.fixture
def gallery() -> InMemoryGallery:
    return InMemoryGallery()


def test_conforms_and_waits_for_confirmation(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [CodeEmbedder()], gallery)
    assert isinstance(r, IdentityResolver)
    out = run(r, track_script(1, 1, 0.0, 5))
    assert [len(o) for o in out] == [0, 0, 1, 1, 1]  # confirm_frames = 3
    assert out[2][0].is_new and out[2][0].gid.startswith("per-")
    assert out[2][0].evidence["fused"] == 1.0  # nothing to confuse it with


def test_same_person_new_track_gets_same_gid(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [CodeEmbedder()], gallery)
    first = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
    later = gids(run(r, track_script(1, 7, 60.0, 5)))[-1]  # new tracker id, a minute later
    other = gids(run(r, track_script(2, 8, 120.0, 5)))[-1]
    assert later == first
    assert other != first
    assert len(gallery.list()) == 2


def test_identity_survives_restart(gallery: InMemoryGallery) -> None:
    r1 = PersistentResolver(config(), [CodeEmbedder()], gallery)
    (gid,) = gids(run(r1, track_script(3, 1, 0.0, 5)))[-1]
    r1.close()
    r2 = PersistentResolver(config(), [CodeEmbedder()], gallery)  # "next day", same store
    obs = run(r2, track_script(3, 1, 86400.0, 5))[-1][0]
    assert obs.gid == gid
    assert not obs.is_new
    assert obs.first_seen == pytest.approx(0.2)  # created when first confirmed


def test_people_seen_together_never_share_a_gid(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [CodeEmbedder()], gallery)
    run(r, track_script(1, 1, 0.0, 5))
    # Two simultaneous tracks that both look like person 1 (twins / reflection).
    script = [(10.0 + 0.1 * k, [det(1, 2), det(1, 3, y=100.0)]) for k in range(20)]
    last = run(r, script)[-1]
    assert len({o.gid for o in last}) == 2


def test_enrolled_identity_is_labelled(gallery: InMemoryGallery) -> None:
    jack = gallery.create_identity(Domain.PERSON, 0.0, label="Jack", enrolled=True)
    emb = CodeEmbedder(noise=0.0)
    for _ in range(3):
        gallery.add(jack, Embedding.from_raw(appearance(5), emb.model_name, Modality.GENERIC), 0.0)
    r = PersistentResolver(config(), [emb], gallery)
    obs = run(r, track_script(5, 1, 100.0, 4))[-1][0]
    assert (obs.gid, obs.label, obs.is_enrolled, obs.is_new) == (jack, "Jack", True, False)
    assert obs.evidence["generic"] > 0.9


def test_tracker_id_switch_is_detected(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(reverify_failures=1), [CodeEmbedder()], gallery)
    (b,) = gids(run(r, track_script(2, 2, 0.0, 5)))[-1]  # person 2 passes by and leaves
    (a,) = gids(run(r, track_script(1, 1, 0.5, 30)))[-1]  # person 1, tracked continuously
    # Track 1 now shows person 2 with no gap (the tracker swapped ids in an occlusion).
    out = gids(run(r, [(3.5 + 0.1 * k, [det(2, 1)]) for k in range(15)]))
    assert out[0] == {a}
    assert out[-1] == {b}


class Halfway(CodeEmbedder):
    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        # Code 1 -> appearance 1; code 9 -> cosine ~0.55 with it (between the thresholds).
        out: list[Embedding | None] = []
        for d in detections:
            code = int(d.bbox_xyxy[0]) // 1000
            vec = appearance(1) if code == 1 else appearance(1) + 2.0 * appearance(99)
            out.append(Embedding.from_raw(vec, self.model_name, self.modality))
        return out


def test_ambiguous_track_becomes_new_identity_after_timeout(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(max_pending_frames=6), [Halfway()], gallery)
    (a,) = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
    out = gids(run(r, track_script(9, 2, 10.0, 8)))
    assert out[:5] == [set()] * 5  # undecided: neither accepted nor clearly new
    assert out[-1] and out[-1] != {a}


def test_without_embedders_each_track_is_a_new_identity(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [], gallery)
    out = gids(run(r, track_script(1, 1, 0.0, 4) + track_script(1, 2, 10.0, 4)))
    assert out[2] and out[6] and out[2] != out[6]


def test_static_landmark_keeps_gid_across_passes(tmp_path: Path) -> None:
    cfg = RecognarConfig(
        classes={"traffic light": ClassPolicy(mobility=Mobility.STATIC, radius_m=2.0)},
        spatial=SpatialConfig(depth_sources=("sensor",), map_path=tmp_path / "map.db"),  # type: ignore[arg-type]
    )
    k = CameraIntrinsics(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
    depth = np.full((100, 100), 8.0)

    def light_frame(t: float) -> Frame:
        return Frame(np.zeros((100, 100, 3), np.uint8), t, intrinsics=k, depth=depth)

    light = Detection(np.array([45.0, 40.0, 55.0, 60.0]), "traffic light", 0.9, track_id=1)
    pose = Pose(0.0, np.eye(4))

    def lap(r: IdentityResolver, start: float) -> set[str]:
        seen: set[str] = set()
        for i in range(5):
            res = r.resolve(light_frame(start + i * 0.1), pose, [light])
            seen |= {o.gid for o in res.observations}
            for o in res.observations:
                assert o.mobility is Mobility.STATIC and o.world_position is not None
        return seen

    r1 = build_resolver(cfg)
    first = lap(r1, 0.0)
    r1.close()  # type: ignore[attr-defined]
    r2 = build_resolver(cfg)
    second = lap(r2, 3600.0)
    r2.close()  # type: ignore[attr-defined]
    assert len(first) == 1 and first == second
    assert next(iter(first)).startswith("lmk-")
    assert SqliteLandmarkMap(cfg.spatial, path=tmp_path / "map.db").get(next(iter(first)))


def test_semi_static_state_changes_are_events(tmp_path: Path) -> None:
    cfg = RecognarConfig(
        classes={
            "fire": ClassPolicy(
                mobility=Mobility.SEMI_STATIC,
                radius_m=5.0,
                min_observations=2,
                lifecycle={"not_seen_after_s": 1.0, "gone_after_s": 2.0},  # type: ignore[arg-type]
            )
        },
        spatial=SpatialConfig(depth_sources=("sensor",), map_path=tmp_path / "map.db"),  # type: ignore[arg-type]
    )
    k = CameraIntrinsics(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
    f = lambda t: Frame(  # noqa: E731
        np.zeros((100, 100, 3), np.uint8), t, intrinsics=k, depth=np.full((100, 100), 10.0)
    )
    fire = Detection(np.array([40.0, 40.0, 60.0, 60.0]), "fire", 0.9, track_id=1)
    pose = Pose(0.0, np.eye(4))
    r = build_resolver(cfg)
    for i in range(3):
        r.resolve(f(i * 0.1), pose, [fire])
    events = []
    for i in range(1, 40):  # fire out, camera still looking at it
        events += r.resolve(f(0.2 + i * 0.1), pose, []).events
    states = [e.observation.state.value for e in events if e.observation.state is not None]
    assert all(e.type is EventType.STATE_CHANGED for e in events)
    assert states[:1] == ["not_seen"]


def test_builder(tmp_path: Path) -> None:
    cfg = config(persistent=False)
    assert isinstance(build_resolver(cfg), TrackIdResolver)
    cfg = RecognarConfig(
        classes=config().classes,
        gallery={"path": tmp_path / "g.db"},  # type: ignore[arg-type]
        embedders=(
            EmbedderConfig(kind="generic_hist", options={"settings": {"deny_classes": []}}),
        ),
    )
    r = build_resolver(cfg)
    assert isinstance(r, PersistentResolver)
    assert [e.modality for e in r.embedders] == [Modality.GENERIC]
    r.close()
    bad = cfg.model_copy(update={"embedders": (EmbedderConfig(kind="nope"),)})
    with pytest.raises(ValueError, match="unknown embedder kind"):
        build_resolver(bad)
    with pytest.raises(ValueError, match="bad options"):
        build_resolver(cfg.model_copy(update={"embedders": (EmbedderConfig(kind="body_onnx"),)}))


def test_embedders_are_only_called_when_needed(gallery: InMemoryGallery) -> None:
    emb: Embedder = CodeEmbedder()
    r = PersistentResolver(config(reverify_every_n_frames=10), [emb], gallery)
    run(r, track_script(1, 1, 0.0, 23))
    # 3 frames to confirm, then a re-verification every 10 frames (frames 13 and 23).
    assert emb.calls == 5  # type: ignore[attr-defined]


def test_occluded_detections_do_not_vote(gallery: InMemoryGallery) -> None:
    emb = CodeEmbedder()
    r = PersistentResolver(config(), [emb], gallery)
    # Two people whose boxes overlap heavily: neither crop is trusted.
    a = Detection(np.array([1000.0, 0.0, 1010.0, 20.0]), "person", 0.9, track_id=1)
    b = Detection(np.array([2001.0, 0.0, 2011.0, 20.0]), "person", 0.9, track_id=2)
    a_over = Detection(np.array([2002.0, 0.0, 2012.0, 20.0]), "person", 0.9, track_id=1)
    for k in range(5):
        r.resolve(frame(0.1 * k), None, [a_over, b])
    assert emb.calls == 0

    # Permanently occluded tracks are still decided (as new identities) after the timeout.
    r2 = PersistentResolver(config(max_pending_frames=6), [CodeEmbedder()], InMemoryGallery())
    out = run(r2, [(0.1 * k, [a_over, b]) for k in range(6)])
    assert out[4] == [] and len({o.gid for o in out[5]}) == 2
    # Once apart, both are identified normally.
    out = run(r, [(1.0 + 0.1 * k, [a, b]) for k in range(4)])
    assert len({o.gid for o in out[-1]}) == 2


def test_covered_fraction() -> None:
    boxes = [np.array([0.0, 0, 10, 10]), np.array([5.0, 0, 15, 10]), np.array([50.0, 0, 60, 10])]
    assert _covered_fraction(boxes) == [0.5, 0.5, 0.0]
    assert _covered_fraction(boxes[:1]) == [0.0]


class LowScaleEmbedder(CodeEmbedder):
    """A model whose genuine scores are low (~0.3, impostors ~0 +- 0.06), like SFace on a
    smaller scale: each frame adds fresh noise to the identity's vector."""

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out: list[Embedding | None] = []
        for d in detections:
            code = int(d.bbox_xyxy[0]) // 1000
            rng = np.random.default_rng(int(frame.timestamp * 1000) + code)
            vec = np.random.default_rng(code).standard_normal(256) + 1.5 * rng.standard_normal(256)
            out.append(Embedding.from_raw(vec, "lowscale@1", self.modality))
        return out


def test_score_calibration_lets_low_scale_models_match(gallery: InMemoryGallery) -> None:
    def returns(r: PersistentResolver) -> bool:
        (first,) = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
        later = gids(run(r, track_script(1, 2, 60.0, 20)))[-1]
        return later == {first}

    raw = PersistentResolver(config(), [LowScaleEmbedder()], InMemoryGallery())
    assert not returns(raw)  # ~0.3 raw is "someone else" on the default scale
    cal = {"lowscale": ScoreCalibration(accept=0.2, reject=0.1)}
    assert returns(PersistentResolver(config(), [LowScaleEmbedder()], gallery, calibrations=cal))
    via_config = config(score_calibration=cal)
    assert returns(PersistentResolver(via_config, [LowScaleEmbedder()], InMemoryGallery()))


def test_builder_passes_embedder_calibration(tmp_path: Path) -> None:
    cfg = RecognarConfig(
        classes=config().classes,
        gallery={"path": tmp_path / "g.db"},  # type: ignore[arg-type]
        embedders=(
            EmbedderConfig(
                kind="generic_hist",
                options={"settings": {"deny_classes": []}},
                calibration=ScoreCalibration(accept=0.95, reject=0.85),
            ),
        ),
    )
    r = build_resolver(cfg)
    assert isinstance(r, PersistentResolver)
    assert r._calibration(r.embedders[0].model_name) == ScoreCalibration(accept=0.95, reject=0.85)
    r.close()


def test_embedding_budget_prioritises_undecided_tracks(gallery: InMemoryGallery) -> None:
    emb = CodeEmbedder()
    seen: list[int] = []
    original = emb.embed

    def spy(frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        seen.append(len(detections))
        return original(frame, detections)

    emb.embed = spy  # type: ignore[method-assign]
    r = PersistentResolver(config(max_embeddings_per_frame=2), [emb], gallery)
    crowd = [det(c, c, y=100.0 * c) for c in range(1, 6)]  # five people, no overlap
    out = run(r, [(0.1 * k, crowd) for k in range(12)])
    assert max(seen) <= 2
    assert len({o.gid for o in out[-1]}) == 5  # everyone is identified, just later


def test_retention_forgets_stale_unenrolled_identities(tmp_path: Path) -> None:
    gallery = InMemoryGallery()
    old = gallery.create_identity(Domain.PERSON, 0.0)
    named = gallery.create_identity(Domain.PERSON, 0.0, label="Ana", enrolled=True)
    recent = gallery.create_identity(Domain.PERSON, 0.0)
    gallery.update(recent, last_seen=9 * 86400.0)
    cfg = config().model_copy(
        update={"gallery": config().gallery.model_copy(update={"retention_days": 7})}
    )
    r = PersistentResolver(cfg, [CodeEmbedder()], gallery)
    r.resolve(frame(10 * 86400.0), None, [])
    assert {x.gid for x in gallery.list()} == {named, recent}
    assert old not in {x.gid for x in gallery.list()}
    # A recording starting at t=0 never deletes anything.
    gallery2 = InMemoryGallery()
    gallery2.create_identity(Domain.PERSON, 5000.0)
    PersistentResolver(cfg, [CodeEmbedder()], gallery2).resolve(frame(0.0), None, [])
    assert len(gallery2.list()) == 1


def test_undecided_track_that_leaves_is_still_reported(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [Halfway()], gallery)
    (a,) = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
    # Code 9 resembles a: ambiguous, and gone after 4 frames (< max_pending_frames 15).
    passing = run(r, track_script(9, 2, 10.0, 4))
    assert all(not o for o in passing)
    assert not r.resolve(frame(11.0), None, []).observations  # gone < lost_after_s
    (obs,) = r.resolve(frame(12.5), None, []).observations
    assert obs.gid != a and obs.is_new
    assert obs.timestamp == pytest.approx(10.3)  # when and where it was last seen
    assert obs.bbox_xyxy[0] == pytest.approx(9002.0)
    assert not r.resolve(frame(13.0), None, []).observations  # reported once


def test_departed_track_matches_when_evidence_suffices(gallery: InMemoryGallery) -> None:
    cfg = config(confirm_frames=3, max_pending_frames=15)
    r = PersistentResolver(cfg, [CodeEmbedder()], gallery)
    (a,) = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
    # Occluded for its first frames (no embedding) -> leaves before deciding normally.
    occluder = det(5, 9)
    occluder.bbox_xyxy[:] = [1001.0, 0, 1011.0, 20]
    run(r, [(10.0 + 0.1 * k, [det(1, 2), occluder]) for k in range(3)])
    run(r, [(10.3, [det(1, 2)])])
    (obs,) = [o for o in r.resolve(frame(13.0), None, []).observations if o.track_id == 2]
    assert obs.gid == a


def test_glimpses_and_disabled_option_are_not_reported(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [Halfway()], gallery)
    run(r, track_script(1, 1, 0.0, 5))
    run(r, track_script(9, 2, 10.0, 2))  # fewer than confirm_frames: maybe a false detection
    assert not r.resolve(frame(13.0), None, []).observations
    r2 = PersistentResolver(config(decide_on_loss=False), [Halfway()], InMemoryGallery())
    run(r2, track_script(1, 1, 0.0, 5) + track_script(9, 2, 10.0, 4))
    assert not r2.resolve(frame(13.0), None, []).observations


def test_track_id_reused_after_a_gap_is_identified_again(gallery: InMemoryGallery) -> None:
    r = PersistentResolver(config(), [CodeEmbedder()], gallery)
    (a,) = gids(run(r, track_script(1, 1, 0.0, 5)))[-1]
    # Same tracker id 1, 3 s later (> lost_after_s), but a different person.
    out = gids(run(r, track_script(2, 1, 3.0, 5)))
    assert out[0] == set()  # not trusted until confirmed again
    (b,) = out[-1]
    assert b != a
    # The first person back on id 1: their old identity again.
    assert gids(run(r, track_script(1, 1, 6.0, 5)))[-1] == {a}
