"""LFW face verification pairs (``pairs.txt``, 10 folds x 300 matched + 300 mismatched).

Lines after the header are either ``name n1 n2`` (same person) or ``name1 n1 name2 n2``;
images live at ``<root>/lfw/<name>/<name>_<nnnn>.jpg`` (or ``<root>/<name>/...``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Pair:
    a: Path
    b: Path
    same: bool


def _image(images: Path, name: str, idx: str) -> Path:
    return images / name / f"{name}_{int(idx):04d}.jpg"


def load_lfw_pairs(root: str | Path, pairs_file: str = "pairs.txt") -> list[Pair]:
    base = Path(root)
    images = base / "lfw" if (base / "lfw").is_dir() else base
    lines = (base / pairs_file).read_text(encoding="utf-8").splitlines()
    pairs: list[Pair] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) == 3:
            name, i, j = parts
            pairs.append(Pair(_image(images, name, i), _image(images, name, j), True))
        elif len(parts) == 4:
            n1, i, n2, j = parts
            pairs.append(Pair(_image(images, n1, i), _image(images, n2, j), False))
    return pairs
