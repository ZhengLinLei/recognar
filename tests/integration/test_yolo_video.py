"""End-to-end run with real YOLO weights on a real video.

Needs ``pip install -e '.[detect]'``, YOLO weights, and a short video with people. Point
``RECOGNAR_TEST_VIDEO`` at the video (default ``tests/fixtures/vtest.avi``) and
``RECOGNAR_TEST_WEIGHTS`` at the weights (default ``weights/yolo11n.pt``).
Run with ``pytest -m integration``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from recognar import cli

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
VIDEO = Path(os.environ.get("RECOGNAR_TEST_VIDEO", ROOT / "tests/fixtures/vtest.avi"))
WEIGHTS = Path(os.environ.get("RECOGNAR_TEST_WEIGHTS", ROOT / "weights/yolo11n.pt"))


@pytest.mark.skipif(importlib.util.find_spec("ultralytics") is None, reason="needs ultralytics")
@pytest.mark.skipif(not VIDEO.is_file(), reason=f"missing test video {VIDEO}")
@pytest.mark.skipif(not WEIGHTS.is_file(), reason=f"missing weights {WEIGHTS}")
def test_yolo_run_produces_person_identities(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        f"detector: {{model: {WEIGHTS}, device: cpu}}\n"
        f"gallery: {{path: {tmp_path / 'gallery.db'}}}\n"
        "classes:\n  person: {mobility: dynamic, domain: person}\n"
    )
    out = tmp_path / "events.jsonl"
    code = cli.main(
        [
            "run",
            "--source",
            str(VIDEO),
            "--config",
            str(config),
            "--output",
            str(out),
            "--max-frames",
            "150",
        ]
    )
    assert code == 0
    events = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = {e["type"] for e in events}
    assert "new_identity" in kinds and "lost" in kinds
    assert all(e["observation"]["cls"] == "person" for e in events)
    assert all(e["observation"]["gid"].startswith("per-") for e in events)
