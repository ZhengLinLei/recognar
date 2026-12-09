from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import recognar

ROOT = Path(__file__).resolve().parents[2]


def test_lazy_facade_and_light_import() -> None:
    from recognar.api import Recognar  # noqa: PLC0415

    assert recognar.Recognar is Recognar
    heavy = "('recognar.api', 'cv2', 'torch')"
    code = f"import recognar, sys; print(any(m in sys.modules for m in {heavy}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_versions_in_sync() -> None:
    v = recognar.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", v)
    for xml in ROOT.glob("ros2/*/package.xml"):
        assert f"<version>{v}</version>" in xml.read_text(), xml
    assert f'version="{v}"' in (ROOT / "ros2/recognar_ros/setup.py").read_text()
