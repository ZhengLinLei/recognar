"""Model weights Recognar's configs refer to, and an explicit way to download them.

Recognar never downloads anything while running: a missing weight file is an error that
names the command to fetch it. Downloads happen only when the user runs
``recognar weights download``, which fetches from the original publishers and checks
each file's SHA-256 before putting it in place.

    recognar weights list
    recognar weights download person        # yolo11n + YuNet + SFace
    recognar weights download yolo11n dinov2_vits14 --dir weights
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DIR = Path("weights")


@dataclass(frozen=True, slots=True)
class WeightFile:
    name: str
    filename: str
    url: str
    sha256: str
    size_mb: float
    licence: str
    used_by: str


WEIGHTS: dict[str, WeightFile] = {
    w.name: w
    for w in (
        WeightFile(
            "yolo11n",
            "yolo11n.pt",
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
            "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
            5.6,
            "AGPL-3.0 (Ultralytics; commercial licence available from Ultralytics)",
            "detector (all configs)",
        ),
        WeightFile(
            "yunet",
            "face_detection_yunet_2023mar.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            0.2,
            "MIT (OpenCV Zoo)",
            "face detection (face_onnx, detector: yunet)",
        ),
        WeightFile(
            "sface",
            "face_recognition_sface_2021dec.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
            38.7,
            "Apache-2.0 (OpenCV Zoo)",
            "face recognition (face_onnx, preset: sface)",
        ),
        WeightFile(
            "dinov2_vits14",
            "dinov2_vits14.safetensors",
            "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/"
            "model.safetensors",
            "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
            88.2,
            "Apache-2.0 (Meta DINOv2, timm)",
            "pets / objects (pet_timm, generic)",
        ),
    )
}

GROUPS: dict[str, tuple[str, ...]] = {
    "person": ("yolo11n", "yunet", "sface"),
    "pet": ("yolo11n", "dinov2_vits14"),
    "all": tuple(WEIGHTS),
}

DOWNLOAD_HINT = "recognar weights download {name}  (see `recognar weights list`)"


def known_weight(path: str | Path) -> WeightFile | None:
    """The registry entry whose file name is ``path``'s, if any."""
    filename = Path(path).name
    return next((w for w in WEIGHTS.values() if w.filename == filename), None)


def missing_weight_message(path: str | Path, what: str = "weights") -> str:
    """Error text for a missing weight file, with the command that fetches it."""
    w = known_weight(path)
    text = f"{what} file not found: {path}. Recognar does not download models at run time"
    if w is None:
        return f"{text}; put the file there or fix the path in the config."
    target = Path(path).parent
    dir_opt = "" if target == DEFAULT_DIR else f" --dir {target}"
    return f"{text}; fetch it with:\n  recognar weights download {w.name}{dir_opt}"


def resolve(names: Iterable[str]) -> list[WeightFile]:
    out: list[WeightFile] = []
    for name in names:
        group = GROUPS.get(name, (name,))
        for n in group:
            if n not in WEIGHTS:
                known = ", ".join([*WEIGHTS, *GROUPS])
                raise ValueError(f"unknown weights {n!r}; known: {known}")
            if WEIGHTS[n] not in out:
                out.append(WEIGHTS[n])
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


Opener = Callable[[str], AbstractContextManager[Any]]
"""Opens a URL; the context value is a binary file-like object (``urlopen`` by default)."""


def download(
    weights: Sequence[WeightFile],
    dest: Path = DEFAULT_DIR,
    *,
    opener: Opener | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Fetch each file into ``dest`` (skipping ones already present with the right hash);
    a file whose hash does not match is deleted and reported as an error."""
    dest.mkdir(parents=True, exist_ok=True)
    open_url = opener or (lambda url: urllib.request.urlopen(url, timeout=60))
    out: list[Path] = []
    for w in weights:
        target = dest / w.filename
        if target.is_file() and sha256(target) == w.sha256:
            log(f"{w.name}: already present ({target})")
            out.append(target)
            continue
        log(f"{w.name}: downloading {w.size_mb:.1f} MB from {w.url}")
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            with open_url(w.url) as resp, tmp.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
            got = sha256(tmp)
            if got != w.sha256:
                raise ValueError(
                    f"{w.name}: checksum mismatch (got {got[:12]}…, expected {w.sha256[:12]}…);"
                    " file discarded"
                )
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        log(f"{w.name}: ok ({target}, licence: {w.licence})")
        out.append(target)
    return out


def describe(dest: Path = DEFAULT_DIR) -> str:
    lines = []
    for w in WEIGHTS.values():
        here = "present" if (dest / w.filename).is_file() else "missing"
        lines.append(
            f"{w.name:<14} {w.size_mb:>6.1f} MB  {here:<8} {w.filename}\n"
            f"{'':<14} {w.used_by}; licence {w.licence}"
        )
    groups = ", ".join(f"{g} = {' + '.join(n)}" for g, n in GROUPS.items() if g != "all")
    lines.append(f"groups: {groups}, all")
    return "\n".join(lines)
