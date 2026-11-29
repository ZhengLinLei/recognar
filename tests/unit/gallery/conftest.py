from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from recognar.core.config import GalleryConfig
from recognar.core.types import Embedding, Modality
from recognar.gallery import SqliteGallery

MakeEmb = Callable[..., Embedding]


@pytest.fixture
def make_emb() -> MakeEmb:
    """``make_emb(seed, model=..., dim=..., quality=..., modality=...)`` -> random unit vector."""

    def _make(
        seed: int | np.ndarray,
        model: str = "m@1",
        dim: int = 16,
        quality: float = 1.0,
        modality: Modality = Modality.GENERIC,
    ) -> Embedding:
        if isinstance(seed, np.ndarray):
            raw = seed
        else:
            raw = np.random.default_rng(seed).standard_normal(dim)
        return Embedding.from_raw(raw, model, modality, quality)

    return _make


@pytest.fixture
def gallery_config(tmp_path: Path) -> GalleryConfig:
    return GalleryConfig(path=tmp_path / "gallery.db", max_prototypes_per_identity=4)


@pytest.fixture
def gallery(gallery_config: GalleryConfig) -> Iterator[SqliteGallery]:
    g = SqliteGallery(gallery_config)
    yield g
    g.close()
