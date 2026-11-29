"""Image re-ID dataset loaders.

* Generic folder layout ``root/<identity>/*.jpg`` (any image extension). Used for faces,
  dogs / cats (WP-D builds on it in ``eval/pet/``) and generic objects.
* Market-1501 naming ``<pid>_c<cam>s<seq>_<frame>_<bbox>.jpg``: ``pid = -1`` is junk,
  ``pid = 0`` (``0000``) are distractors (kept in the gallery, never a correct match).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_MARKET_RE = re.compile(r"^(-?\d+)_c(\d+)")


@dataclass(frozen=True, slots=True)
class ImageSample:
    path: Path
    label: int
    camera: int | None = None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load_folder_dataset(root: str | Path) -> tuple[list[ImageSample], list[str]]:
    """Samples of ``root/<identity>/<image>`` and the identity names (label = index)."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(base)
    names = sorted(d.name for d in base.iterdir() if d.is_dir())
    samples = [
        ImageSample(path, label)
        for label, name in enumerate(names)
        for path in _images(base / name)
    ]
    return samples, names


def parse_market_name(name: str) -> tuple[int, int]:
    """``"0002_c1s1_000451_03.jpg"`` -> ``(2, 1)`` (pid, camera)."""
    m = _MARKET_RE.match(name)
    if m is None:
        raise ValueError(f"not a Market-1501 file name: {name}")
    return int(m.group(1)), int(m.group(2))


def load_market_split(folder: str | Path) -> list[ImageSample]:
    out: list[ImageSample] = []
    for path in _images(Path(folder)):
        pid, cam = parse_market_name(path.name)
        out.append(ImageSample(path, pid, cam))
    return out


def load_market1501(root: str | Path) -> dict[str, list[ImageSample]]:
    """``{"query", "gallery", "train"}`` from an extracted ``Market-1501-v15.09.15``."""
    base = Path(root)
    splits = {"query": "query", "gallery": "bounding_box_test", "train": "bounding_box_train"}
    out: dict[str, list[ImageSample]] = {}
    for key, sub in splits.items():
        if (base / sub).is_dir():
            out[key] = load_market_split(base / sub)
    if "query" not in out or "gallery" not in out:
        raise FileNotFoundError(f"{base} has no query/ and bounding_box_test/ folders")
    return out


def split_query_gallery(
    samples: list[ImageSample], queries_per_id: int = 1
) -> tuple[list[ImageSample], list[ImageSample]]:
    """For folder datasets: the first ``queries_per_id`` images of each identity with at
    least two images become queries, the rest the gallery."""
    by_label: dict[int, list[ImageSample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)
    query: list[ImageSample] = []
    gallery: list[ImageSample] = []
    for items in by_label.values():
        k = queries_per_id if len(items) > queries_per_id else 0
        query += items[:k]
        gallery += items[k:]
    return query, gallery
