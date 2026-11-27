from __future__ import annotations

from pathlib import Path

import pytest

from recognar.core.interfaces import FrameSource
from recognar.sources.video import VideoFileSource, open_source


def test_reads_all_frames_with_deterministic_timestamps(synthetic_video: Path) -> None:
    src = VideoFileSource(synthetic_video, camera_id="front", start_time=100.0)
    assert isinstance(src, FrameSource)
    frames = list(src.frames())
    src.close()
    assert len(frames) == 10
    assert frames[0].image.shape == (48, 64, 3)
    assert frames[0].camera_id == "front"
    assert [round(f.timestamp, 3) for f in frames[:3]] == [100.0, 100.1, 100.2]


def test_stride_and_max_frames(synthetic_video: Path) -> None:
    with VideoFileSource(synthetic_video, stride=3, max_frames=2) as src:
        stamps = [round(f.timestamp, 3) for f in src.frames()]
    assert stamps == [0.0, 0.3]


def test_missing_file_and_bad_stride(tmp_path: Path, synthetic_video: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "nope.mp4")
    with pytest.raises(ValueError):
        VideoFileSource(synthetic_video, stride=0)


def test_open_source_dispatches_files(synthetic_video: Path) -> None:
    src = open_source(str(synthetic_video), max_frames=1)
    assert isinstance(src, VideoFileSource)
    assert len(list(src.frames())) == 1
    src.close()
