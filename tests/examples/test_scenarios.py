"""End-to-end scenario demos (E4).

The synthetic ones (fire patrol, street landmarks) need no model or data and run with
the unit tests. The appearance ones need local weights and datasets and are marked
``integration`` (skipped when the files are missing).
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from examples import fire_patrol, pet_finder, server_room_guard, street_landmarks

ROOT = Path(__file__).resolve().parents[2]


def test_fire_patrol_same_fire_same_gid_next_day(tmp_path: Path) -> None:
    gids = fire_patrol.demo(tmp_path, verbose=False)
    assert len(gids["A"]) == 1  # burning on both days: one gid
    assert len(gids["B"]) == 1 and len(gids["C"]) == 1
    assert len({gids["A"][0], gids["B"][0], gids["C"][0]}) == 3


def test_fire_patrol_extinguished_fire_is_not_seen(tmp_path: Path) -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        gids = fire_patrol.demo(tmp_path, verbose=True)
    day2 = buf.getvalue().split("--- after day 2")[1]
    line_b = next(line for line in day2.splitlines() if gids["B"][0] in line)
    assert "not_seen" in line_b
    for name in ("A", "C"):
        assert "active" in next(line for line in day2.splitlines() if gids[name][0] in line)


def test_street_landmarks_keep_gids_across_laps_and_restart(tmp_path: Path) -> None:
    per_lap = street_landmarks.demo(tmp_path, verbose=False)
    assert set(per_lap) == {o.name for o in street_landmarks.world()}
    first = {}
    for name, laps in per_lap.items():
        assert all(len(g) == 1 for g in laps), (name, laps)  # one gid per lap
        assert laps[0] == laps[1] == laps[2], (name, laps)  # the same on every lap
        first[name] = next(iter(laps[0]))
    assert len(set(first.values())) == len(first)  # no two landmarks merged


LFW = ROOT / "data/lfw"
FACE_WEIGHTS = [
    ROOT / "weights/face_detection_yunet_2023mar.onnx",
    ROOT / "weights/face_recognition_sface_2021dec.onnx",
]


@pytest.mark.integration
@pytest.mark.skipif(
    not (LFW / "lfw").is_dir() or not all(p.is_file() for p in FACE_WEIGHTS),
    reason="needs data/lfw and the YuNet + SFace weights",
)
def test_server_room_guard_on_lfw(tmp_path: Path) -> None:
    r = server_room_guard.demo(tmp_path, LFW, verbose=False)
    assert r.authorised_alerts == 0
    assert r.stranger_alerts == r.stranger_visits
    assert r.enrolled_label_on_stranger == 0


DOGS = ROOT / "data/dogfacenet/after_4_bis"
DINO = ROOT / "weights/dinov2_vits14.safetensors"


@pytest.mark.integration
@pytest.mark.skipif(
    not DOGS.is_dir() or not DINO.is_file(), reason="needs DogFaceNet and DINOv2 weights"
)
def test_pet_finder_on_dogfacenet() -> None:
    # 8 held-out dogs play Jack in turn (88 visits of Jack, 480 of other dogs).
    r = pet_finder.demo_many(DOGS, jacks=8, others=60)
    assert r.jack_found >= 0.7 * r.jack_visits  # measured 65/88
    assert r.others_called_jack <= 0.01 * r.other_visits  # measured 3/480


@pytest.mark.integration
@pytest.mark.skipif(
    not DOGS.is_dir() or not DINO.is_file() or not pet_finder.HEAD.is_file(),
    reason="needs DogFaceNet, DINOv2 weights and the trained head (eval/pet/finetune.py)",
)
def test_pet_finder_with_dogfacenet_head() -> None:
    r = pet_finder.demo_many(DOGS, jacks=8, others=60, head=pet_finder.HEAD)
    assert r.jack_found >= 0.88 * r.jack_visits  # measured 81/88
    assert r.others_called_jack <= 0.015 * r.other_visits  # measured 4/480


@pytest.mark.integration
@pytest.mark.skipif(
    not LFW.is_dir() or not (ROOT / "weights/yolo11n.pt").is_file(),
    reason="needs LFW, YOLO and the face weights",
)
def test_server_room_guard_live_run_with_photos(tmp_path: Path) -> None:
    """``run(..., photos=...)`` on a video: enrols the operator from photos, shows them,
    recognises them on camera and alerts on a stranger."""
    import cv2  # noqa: PLC0415
    from examples.viewer import Viewer  # noqa: PLC0415

    people = sorted(p for p in (LFW / "lfw").iterdir() if p.is_dir())
    owner = max(people, key=lambda p: len(list(p.glob("*.jpg"))))
    stranger = next(p for p in people if p != owner)
    photos = sorted(owner.glob("*.jpg"))
    video = tmp_path / "room.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    blank = np.full((480, 640, 3), 90, np.uint8)
    for img_path in (photos[10], sorted(stranger.glob("*.jpg"))[0]):
        canvas = blank.copy()
        canvas[115:365, 195:445] = cv2.imread(str(img_path))
        for _ in range(20):
            out.write(canvas)
        for _ in range(30):
            out.write(blank)
    out.release()

    viewer = Viewer("guard", enabled=False)
    guard = server_room_guard.run(
        server_room_guard.demo_config(tmp_path), str(video), viewer, photos[:5], "Operator"
    )
    assert viewer._reference is not None and viewer._reference[1] == "authorised: Operator"
    assert [e.observation.label for e in guard.authorised] == ["Operator"]
    assert guard.alerts  # the stranger (LFW photos may also show people in the background)
    assert all(e.observation.label is None for e in guard.alerts)
