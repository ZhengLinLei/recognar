from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest

from recognar import cli, weights
from recognar.core.config import DetectorConfig


def fake(content: bytes, name: str = "yolo11n") -> weights.WeightFile:
    return replace(weights.WEIGHTS[name], sha256=hashlib.sha256(content).hexdigest())


def opener(content: bytes, calls: list[str]) -> weights.Opener:
    def open_url(url: str) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(content)

    return open_url


def test_download_checks_hash_and_skips_present_files(tmp_path: Path) -> None:
    w = fake(b"model bytes")
    calls: list[str] = []
    (path,) = weights.download([w], tmp_path, opener=opener(b"model bytes", calls), log=str)
    assert path.read_bytes() == b"model bytes" and calls == [w.url]
    weights.download([w], tmp_path, opener=opener(b"model bytes", calls), log=str)
    assert len(calls) == 1  # already present with the right hash


def test_download_rejects_wrong_checksum(tmp_path: Path) -> None:
    w = fake(b"expected")
    with pytest.raises(ValueError, match="checksum mismatch"):
        weights.download([w], tmp_path, opener=opener(b"tampered", []), log=str)
    assert list(tmp_path.iterdir()) == []  # nothing left behind


def test_resolve_groups_and_unknown_names() -> None:
    assert [w.name for w in weights.resolve(["person", "pet"])] == [
        "yolo11n",
        "yunet",
        "sface",
        "dinov2_vits14",
    ]
    with pytest.raises(ValueError, match="unknown weights 'nope'"):
        weights.resolve(["nope"])


def test_missing_weight_message_names_the_command() -> None:
    msg = weights.missing_weight_message("weights/yolo11n.pt", "detector")
    assert "recognar weights download yolo11n" in msg and "--dir" not in msg
    assert "--dir models" in weights.missing_weight_message("models/yolo11n.pt")
    assert "fix the path" in weights.missing_weight_message("custom/fire.pt")


def test_detector_refuses_missing_file_instead_of_downloading(tmp_path: Path) -> None:
    pytest.importorskip("ultralytics")
    from recognar.detect.yolo import YoloDetector  # noqa: PLC0415

    with pytest.raises(FileNotFoundError, match="recognar weights download yolo11n"):
        YoloDetector(DetectorConfig(model=str(tmp_path / "yolo11n.pt")))


def test_cli_weights_list_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["weights", "--dir", str(tmp_path), "list"]) == 0
    out = capsys.readouterr().out
    assert "yolo11n" in out and "missing" in out and "AGPL-3.0" in out
    assert cli.main(["weights", "--dir", str(tmp_path), "download", "nope"]) == 1
    assert "unknown weights" in capsys.readouterr().err


def test_registry_matches_the_shipped_configs() -> None:
    from recognar.core.config import load_config  # noqa: PLC0415

    root = Path(__file__).resolve().parents[2]
    for cfg_path in [root / "configs/default.yaml", *sorted(root.glob("configs/scenarios/*.yaml"))]:
        cfg = load_config(cfg_path)
        paths = [cfg.detector.model] + [
            str(v) for e in cfg.embedders for k, v in e.options.items() if k.endswith("_path")
        ]
        for p in paths:
            if "fire_smoke" in p:  # custom-trained, not published
                continue
            assert weights.known_weight(p) is not None, (cfg_path.name, p)


def test_cli_run_reports_missing_detector_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("ultralytics")
    pytest.importorskip("cv2")
    video = Path(__file__).resolve().parents[1] / "fixtures/vtest.avi"
    config = tmp_path / "c.yaml"
    config.write_text(
        f"detector: {{model: {tmp_path / 'yolo11n.pt'}}}\n"
        f"gallery: {{path: {tmp_path / 'g.db'}}}\n"
        "classes:\n  person: {mobility: dynamic, domain: person}\n"
    )
    args = ["run", "--config", str(config), "--source", str(video), "--output", "-"]
    assert cli.main(args) == 1
    assert "recognar weights download yolo11n" in capsys.readouterr().err
