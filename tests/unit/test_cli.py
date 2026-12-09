from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recognar import cli
from recognar.core.config import RecognarConfig
from recognar.core.types import Detection, Frame


class _SquareDetector:
    """Detects the moving white square of the synthetic video as one tracked person."""

    class_names = ("person",)

    def detect(self, frame: Frame) -> list[Detection]:
        ys, xs = np.nonzero(frame.image[:, :, 0] > 128)
        if len(xs) == 0:
            return []
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)
        return [Detection(bbox_xyxy=box, cls="person", score=0.9, track_id=1)]

    def reset(self) -> None:
        pass


def test_run_writes_events(
    synthetic_video: Path,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_build(cfg: RecognarConfig) -> _SquareDetector:
        return _SquareDetector()

    monkeypatch.setattr(cli, "build_detector", fake_build)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"gallery: {{path: {tmp_path / 'gallery.db'}}}\n"
        "classes:\n  person: {mobility: dynamic, domain: person}\n"
    )
    out = tmp_path / "events.jsonl"

    def run() -> list[dict[str, Any]]:
        code = cli.main(
            ["run", "--source", str(synthetic_video), "--config", str(config), "--output", str(out)]
        )
        assert code == 0
        return [json.loads(line) for line in out.read_text().splitlines()]

    events = run()
    kinds = [e["type"] for e in events]
    # No embedders configured: the track becomes a new persistent identity once confirmed
    # (confirm_frames=3), so frames 3..10 are observed.
    assert kinds[:2] == ["new_identity", "unknown_present"]
    assert kinds[-1] == "lost"
    assert kinds.count("updated") == 7
    (gid,) = {e["observation"]["gid"] for e in events}
    assert gid.startswith("per-")
    assert (tmp_path / "gallery.db").is_file()
    assert "10 frames" in capsys.readouterr().err


def test_run_fails_cleanly_on_missing_source(repo_root: Path) -> None:
    code = cli.main(
        ["run", "--source", "missing.mp4", "--config", str(repo_root / "configs/default.yaml")]
    )
    assert code == 1


STATIC = "classes:\n  traffic light: {mobility: static}\n"
K = "camera: {intrinsics: {fx: 100, fy: 100, cx: 32, cy: 24, width: 64, height: 48}}\n"


def test_run_static_classes_need_pose_and_intrinsics(
    synthetic_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "c.yaml"
    config.write_text(STATIC)
    assert cli.main(["run", "--source", str(synthetic_video), "--config", str(config)]) == 1
    assert "--pose" in capsys.readouterr().err
    pose = tmp_path / "poses.txt"
    pose.write_text("0 0 0 0 0 0 0 1\n100 0 0 0 0 0 0 1\n")
    args = ["run", "--source", str(synthetic_video), "--config", str(config), "--pose", str(pose)]
    assert cli.main(args) == 1
    assert "camera.intrinsics" in capsys.readouterr().err


def test_run_with_pose(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[object] = []

    class Spy(_SquareDetector):
        class_names = ("traffic light",)

        def detect(self, frame: Frame) -> list[Detection]:
            seen.append(frame.intrinsics)
            return []

    monkeypatch.setattr(cli, "build_detector", lambda cfg: Spy())
    config = tmp_path / "c.yaml"
    config.write_text(STATIC + K + f"spatial: {{map_path: {tmp_path / 'map.db'}}}\n")
    pose = tmp_path / "poses.txt"
    pose.write_text("0 0 0 0 0 0 0 1\n100 0 0 0 0 0 0 1\n")
    out = tmp_path / "e.jsonl"
    args = ["run", "--source", str(synthetic_video), "--config", str(config), "--pose", str(pose)]
    code = cli.main([*args, "--output", str(out)])
    assert code == 0, capsys.readouterr().err
    assert seen and all(k is not None and k.fx == 100 for k in seen)  # type: ignore[attr-defined]


def test_enroll(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import cv2  # noqa: PLC0415

    photos = []
    rng = np.random.default_rng(0)
    for i in range(2):  # textured photos: the histogram embedder rates flat images low
        p = tmp_path / f"jack{i}.png"
        cv2.imwrite(str(p), rng.integers(0, 255, (160, 120, 3), dtype=np.uint8))
        photos.append(str(p))
    config = tmp_path / "c.yaml"
    config.write_text(
        f"gallery: {{path: {tmp_path / 'g.db'}}}\n"
        "embedders:\n  - {kind: generic_hist, options: {settings: {deny_classes: []}}}\n"
        "classes:\n  dog: {mobility: dynamic, domain: pet, modalities: [generic]}\n"
    )
    args = ["enroll", "--config", str(config), "--label", "Jack", "--class", "dog"]
    assert cli.main([*args, *photos, str(tmp_path / "missing.png")]) == 0
    io = capsys.readouterr()
    assert "enrolled 'Jack'" in io.out and "skipped" in io.err
    assert cli.main([*args, photos[0]]) == 0
    assert "added samples to 'Jack'" in capsys.readouterr().out
    assert cli.main([*args[:-1], "cat", photos[0]]) == 1  # class not in the config


def test_run_realtime_and_profile(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "build_detector", lambda cfg: _SquareDetector())
    config = tmp_path / "c.yaml"
    config.write_text(
        f"gallery: {{path: {tmp_path / 'g.db'}}}\n"
        "classes:\n  person: {mobility: dynamic, domain: person}\n"
    )
    args = ["run", "--source", str(synthetic_video), "--config", str(config), "--output", "-"]
    assert cli.main([*args, "--realtime", "--profile"]) == 0
    err = capsys.readouterr().err
    assert "real time: 10 frames read" in err
    assert "stage" in err and "detect" in err and "frame" in err


def test_gallery_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from recognar.core.config import GalleryConfig  # noqa: PLC0415
    from recognar.core.types import Domain  # noqa: PLC0415
    from recognar.gallery.sqlite_gallery import SqliteGallery  # noqa: PLC0415

    db = tmp_path / "g.db"
    g = SqliteGallery(GalleryConfig(path=db))
    stale = g.create_identity(Domain.PERSON, 0.0)
    ana = g.create_identity(Domain.PERSON, 0.0, label="Ana", enrolled=True)
    keep = g.create_identity(Domain.PET, 0.0)
    g.update(keep, last_seen=1e6)
    g.close()
    config = tmp_path / "c.yaml"
    config.write_text(f"gallery: {{path: {db}}}\n")
    base = ["gallery", "--config", str(config)]

    assert cli.main([*base, "list"]) == 0
    out = capsys.readouterr()
    assert all(gid in out.out for gid in (stale, ana, keep)) and "3 identities" in out.err
    assert cli.main([*base, "list", "--enrolled"]) == 0
    assert capsys.readouterr().out.count("\n") == 1

    assert cli.main([*base, "purge", "--days", "1", "--now", str(1e6)]) == 0
    assert "forgot 1" in capsys.readouterr().out
    assert cli.main([*base, "delete", "--label", "Ana"]) == 0
    assert f"deleted {ana}" in capsys.readouterr().out
    assert cli.main([*base, "delete", "per-nope"]) == 1
    assert cli.main([*base, "purge"]) == 1  # no --days and no retention_days

    g = SqliteGallery(GalleryConfig(path=db))
    assert [r.gid for r in g.list()] == [keep]
    g.close()
    missing = tmp_path / "m.yaml"
    missing.write_text(f"gallery: {{path: {tmp_path / 'none.db'}}}\n")
    assert cli.main(["gallery", "--config", str(missing), "list"]) == 1
