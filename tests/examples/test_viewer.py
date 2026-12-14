from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from examples.sim import FrameList
from examples.viewer import Viewer, attach, tag

from examples import fire_patrol, street_landmarks
from recognar.core.types import (
    Domain,
    EventType,
    Frame,
    IdentityEvent,
    IdentityObservation,
    LandmarkState,
    Mobility,
)

pytest.importorskip("cv2")


def obs(gid: str, t: float, **kw: object) -> IdentityObservation:
    fields: dict[str, object] = {
        "gid": gid,
        "cls": "traffic light",
        "domain": Domain.OBJECT,
        "mobility": Mobility.STATIC,
        "bbox_xyxy": np.array([10.0, 10, 50, 90]),
        "confidence": 0.9,
        "timestamp": t,
        "first_seen": t,
        "last_seen": t,
    }
    fields.update(kw)
    return IdentityObservation(**fields)  # type: ignore[arg-type]


def test_render_draws_boxes_map_and_log_without_a_window() -> None:
    v = Viewer("t", enabled=False)
    frames = [Frame(np.zeros((120, 160, 3), np.uint8), float(t)) for t in range(3)]
    it = v.wrap(FrameList(iter(frames))).frames()
    next(it)
    o = obs("lmk-aaaa1234", 0.0, world_position=np.array([3.0, 4.0, 0.0]))
    v([IdentityEvent(EventType.NEW_IDENTITY, o, 0.0)])
    img = v.render()
    assert img.shape[0] == 480 + 28 and img.shape[1] > 160 * 4
    assert len(v._places) == 1 and "lmk-aaaa1234" in v._boxes
    next(it)  # next frame: boxes are per frame
    assert v._boxes == {}
    gone = obs("lmk-aaaa1234", 1.0, state=LandmarkState.GONE)
    v([IdentityEvent(EventType.STATE_CHANGED, gone, 1.0)])
    assert "gone" in v._log[0][0]
    assert tag(o) == "tl 1234" and tag(obs("x", 0, label="Ana")) == "Ana"
    v.render()


def test_keys_pause_step_speed_and_quit() -> None:
    v = Viewer("t", enabled=False, delay_ms=40)
    v._keys(ord(" "))
    assert v.paused
    v._keys(ord("n"))
    assert v._step
    v._keys(ord("+"))
    assert v.delay_ms == 20
    v._keys(ord("-"))
    v._keys(ord("-"))
    assert v.delay_ms == 80
    v._keys(ord("q"))
    assert v.quit
    frames = [Frame(np.zeros((8, 8, 3), np.uint8), float(t)) for t in range(5)]
    assert list(v.wrap(FrameList(iter(frames))).frames()) == []  # quit stops the source


def test_demos_with_a_hidden_viewer_give_the_same_results(tmp_path: Path) -> None:
    (tmp_path / "f").mkdir()
    (tmp_path / "s").mkdir()
    v = Viewer("fire", enabled=False)
    gids = fire_patrol.demo(tmp_path / "f", verbose=False, viewer=v)
    assert len(set(gids["A"])) == 1  # the same fire keeps its gid on day 2
    assert v._places and None in v._trail  # map filled, trail broken between days
    v.render()
    s = Viewer("street", enabled=False)
    per_lap = street_landmarks.demo(tmp_path / "s", verbose=False, viewer=s)
    assert all(len(set().union(*laps)) == 1 for laps in per_lap.values())
    assert s.note.startswith("lap 3")


def test_attach_without_viewer_is_transparent() -> None:
    src = FrameList(iter([]))
    assert attach(None, object(), src) == (src, None)  # type: ignore[arg-type]
    calls: list[int] = []
    _, cb = attach(None, object(), src, lambda e: calls.append(len(e)))  # type: ignore[arg-type]
    assert cb is not None
    cb([])
    assert calls == [0]


def test_no_window_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert fire_patrol.main(["--demo", "--no-window"]) == 0
    assert "gids per true fire" in capsys.readouterr().out


def test_reference_photo_and_announcements() -> None:
    v = Viewer("t", enabled=False)
    frames = [Frame(np.zeros((240, 320, 3), np.uint8), t / 10) for t in range(40)]
    it = v.wrap(FrameList(iter(frames))).frames()
    next(it)
    v.set_reference(np.full((60, 40, 3), 200, np.uint8), "Ana", idle="authorised: {name}")
    assert v._reference is not None and v._reference[1:] == ("authorised: Ana", "Ana: FOUND")
    v.announce("ALERT", highlight=False)
    assert v._ref_found_until < 0 and v._banner is not None
    v.announce("Ana present")
    assert v._ref_found_until == pytest.approx(2.0)
    assert v._log[0][0] == "Ana present"
    v.render()
    for _ in range(30):  # 3 s later the banner is gone
        next(it)
    assert v._frame is not None and v._frame.timestamp > v._banner[2]
    v.render()
