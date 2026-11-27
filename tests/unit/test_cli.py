from __future__ import annotations

import json
from pathlib import Path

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
    out = tmp_path / "events.jsonl"
    code = cli.main(
        [
            "run",
            "--source",
            str(synthetic_video),
            "--config",
            str(repo_root / "configs/default.yaml"),
            "--output",
            str(out),
        ]
    )
    assert code == 0
    events = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "new_identity"
    assert kinds[-1] == "lost"
    assert kinds.count("updated") == 9
    assert {e["observation"]["gid"] for e in events} == {"trk-cam0-1"}
    assert "10 frames" in capsys.readouterr().err


def test_run_fails_cleanly_on_missing_source(repo_root: Path) -> None:
    code = cli.main(
        ["run", "--source", "missing.mp4", "--config", str(repo_root / "configs/default.yaml")]
    )
    assert code == 1
