from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from examples import webcam_enroll as we
from fakes import InMemoryGallery, ScriptedDetector
from recognar.core.config import ClassPolicy, RecognarConfig
from recognar.core.types import (
    Detection,
    Domain,
    Embedding,
    EventType,
    Frame,
    Mobility,
    Modality,
)
from recognar.resolver.identity_resolver import PersistentResolver


class WhoEmbedder:
    """Person ``k`` is a box whose x1 is ``1000 * k``: one fixed appearance per person."""

    model_name = "who@test"
    modality = Modality.FACE

    def supports(self, cls: str) -> bool:
        return cls == "person"

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        return [
            Embedding.from_raw(
                np.random.default_rng(int(d.bbox_xyxy[0]) // 1000).standard_normal(64),
                self.model_name,
                self.modality,
            )
            for d in detections
        ]


def person(k: int, track: int) -> Detection:
    x = 1000.0 * k
    return Detection(np.array([x, 0, x + 50, 100.0]), "person", 0.9, track_id=track)


def setup(script: dict[float, list[Detection]], **kw: object) -> we.LiveEnroller:
    cfg = RecognarConfig(
        classes={
            "person": ClassPolicy(
                mobility=Mobility.DYNAMIC, domain=Domain.PERSON, modalities=(Modality.FACE,)
            )
        }
    )
    resolver = PersistentResolver(cfg, [WhoEmbedder()], InMemoryGallery())
    _, live = we.build(cfg, ScriptedDetector(script, ["person"]), resolver, **kw)  # type: ignore[arg-type]
    return live


def frames(live: we.LiveEnroller, times: Sequence[float]) -> list[list[EventType]]:
    return [[e.type for e in live.step(Frame(np.zeros((8, 8, 3), np.uint8), t))] for t in times]


def type_keys(live: we.LiveEnroller, text: str) -> None:
    for ch in text:
        assert live.handle_key(ord(ch))


def test_enrol_a_stranger_by_keyboard_and_recognise_them_later() -> None:
    t1 = [round(0.1 * i, 1) for i in range(6)]
    t2 = [round(10 + 0.1 * i, 1) for i in range(6)]
    script = {t: [person(1, 1), person(2, 2)] for t in t1} | {t: [person(1, 7)] for t in t2}
    live = setup(script)
    frames(live, t1[:4])
    assert len(live.strangers()) == 2 and not any(p.enrolled for p in live.visible.values())

    strangers = live.strangers()
    k = next(i for i, p in enumerate(strangers) if p.box[0] == 1000.0)  # person 1
    first = strangers[k].gid
    assert live.handle_key(ord("1") + k) and live.naming == first
    type_keys(live, "Anx")
    live.handle_key(8)  # Backspace
    type_keys(live, "a")
    live.handle_key(13)  # Enter
    assert live.naming is None and live.visible[first].label == "Ana"
    frames(live, t1[4:])
    obs_label = {p.gid: p.label for p in live.visible.values()}
    assert obs_label[first] == "Ana"  # observations carry the label at once
    assert len(live.strangers()) == 1

    # Person 1 comes back later with a new track id: recognised by name.
    events = frames(live, t2)
    assert EventType.ENROLLED_MATCH in {e for es in events for e in es}
    (p,) = live.visible.values()
    assert p.gid == first and p.label == "Ana"


def test_escape_cancels_and_q_quits() -> None:
    live = setup({round(0.1 * i, 1): [person(3, 1)] for i in range(5)})
    frames(live, [round(0.1 * i, 1) for i in range(5)])
    live.handle_key(ord("1"))
    type_keys(live, "Bob")
    live.handle_key(27)
    assert live.naming is None and live.strangers()
    assert live.handle_key(ord("9"))  # no 9th stranger: ignored
    assert live.naming is None
    assert not live.handle_key(ord("q"))


def test_auto_mode_names_every_stranger() -> None:
    times = [round(0.1 * i, 1) for i in range(5)]
    named: list[str] = []
    live = setup(
        {t: [person(1, 1), person(2, 2)] for t in times},
        auto=True,
        on_enrol=lambda gid, name: named.append(name),
    )
    frames(live, times)
    assert sorted(named) == ["Person 1", "Person 2"]
    assert all(p.enrolled for p in live.visible.values())


def test_draw_and_config(tmp_path: object) -> None:
    times = [round(0.1 * i, 1) for i in range(4)]
    live = setup({t: [person(1, 1)] for t in times})
    frames(live, times)
    image = np.zeros((200, 2000, 3), np.uint8)
    assert we.draw(image, live).any()
    cfg = we.webcam_config(tmp_path / "w.db")  # type: ignore[operator]
    assert not cfg.gallery.encrypt and not cfg.outputs
    assert all(
        Path(v).is_absolute()
        for e in cfg.embedders
        for k, v in e.options.items()
        if k.endswith("_path")
    )


class FaceOnlyFor(WhoEmbedder):
    """Person 5 never shows a face (no embedding)."""

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out = super().embed(frame, detections)
        pairs = zip(detections, out, strict=True)
        return [None if int(d.bbox_xyxy[0]) // 1000 == 5 else e for d, e in pairs]


def test_people_without_a_face_cannot_be_enrolled() -> None:
    times = [round(0.1 * i, 1) for i in range(20)]
    cfg = RecognarConfig(
        classes={
            "person": ClassPolicy(
                mobility=Mobility.DYNAMIC, domain=Domain.PERSON, modalities=(Modality.FACE,)
            )
        }
    )
    resolver = PersistentResolver(cfg, [FaceOnlyFor()], InMemoryGallery())
    script = {t: [person(1, 1), person(5, 2)] for t in times}
    named: list[str] = []
    _, live = we.build(
        cfg,
        ScriptedDetector(script, ["person"]),  # type: ignore[arg-type]
        resolver,
        auto=True,
        on_enrol=lambda gid, name: named.append(name),
    )
    frames(live, times)
    assert len(live.visible) == 2  # both have a gid...
    assert named == ["Person 1"]  # ...but only the one with a face is enrolled
    back = next(p for p in live.visible.values() if not p.enrolled)
    assert not live.enrol(back.gid, "X")
    assert we.draw(np.zeros((200, 6000, 3), np.uint8), live).any()
