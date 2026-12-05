"""Resolver factories for the benchmarks (``--resolver eval.runners.resolvers:<name>``).

``persistent_hist`` runs the real ``PersistentResolver`` with the weight-free colour
histogram embedder, which is enough for the synthetic scenarios (each identity has its own
colour). The gallery lives in a temporary directory created once per process, so a new
resolver built for the next session re-opens the *same* store: that is what makes
identities persist across simulated restarts.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from recognar.core.config import RecognarConfig
from recognar.core.interfaces import IdentityResolver
from recognar.core.types import Detection, Embedding, Frame, Mobility, Modality
from recognar.embed.generic import GenericEmbedder, GenericEmbedderSettings
from recognar.resolver.builder import build_resolver

_STORE_DIR: Path | None = None


def _store_dir() -> Path:
    global _STORE_DIR  # noqa: PLW0603  (one store per benchmark process, by design)
    if _STORE_DIR is None:
        _STORE_DIR = Path(tempfile.mkdtemp(prefix="recognar-bench-"))
    return _STORE_DIR


# Thresholds for the colour histogram, calibrated on synthetic crops (40 identities):
# genuine cosine p5 = 0.84, impostor p99 = 0.96. The defaults (0.6 / 0.4) are meant for
# neural embedders and would merge similar colours.
HIST_ACCEPT = 0.95
HIST_REJECT = 0.85


def persistent_hist(config: RecognarConfig) -> IdentityResolver:
    """Persistent resolver + histogram embedder with the default (neural) thresholds."""
    return _persistent_hist(config, calibrated=False)


def persistent_hist_calibrated(config: RecognarConfig) -> IdentityResolver:
    """Persistent resolver + histogram embedder with thresholds calibrated for it."""
    return _persistent_hist(config, calibrated=True)


def _with_store(config: RecognarConfig) -> RecognarConfig:
    """Dynamic classes use the generic modality; the gallery lives in the bench store."""
    classes = {
        name: (
            policy.model_copy(update={"modalities": (Modality.GENERIC,)})
            if policy.mobility is Mobility.DYNAMIC
            else policy
        )
        for name, policy in config.classes.items()
    }
    cfg = config.model_copy(
        update={
            "classes": classes,
            "gallery": config.gallery.model_copy(update={"path": _store_dir() / "gallery.db"}),
        }
    )
    return cfg


def _persistent_hist(config: RecognarConfig, calibrated: bool) -> IdentityResolver:
    cfg = _with_store(config)
    if calibrated:
        cfg = cfg.model_copy(
            update={
                "resolver": cfg.resolver.model_copy(
                    update={"accept_threshold": HIST_ACCEPT, "reject_threshold": HIST_REJECT}
                )
            }
        )
    embedder = GenericEmbedder(
        settings=GenericEmbedderSettings(
            allow_classes=tuple(cfg.classes), deny_classes=(), min_crop_px=8, good_crop_px=24
        )
    )
    return build_resolver(cfg, embedders=[embedder])


class OracleColourEmbedder:
    """Diagnostic embedder for synthetic scenes: recovers the ground-truth identity from the
    crop's centre colour and returns that identity's random unit vector. It measures the
    resolver's own ceiling, independent of embedder quality."""

    def __init__(self, max_identities: int = 500, dim: int = 64) -> None:
        from eval.synthetic import identity_colour  # noqa: PLC0415

        self._ids = np.arange(1, max_identities + 1)
        self._colours = np.stack([identity_colour(int(i)) for i in self._ids]).astype(float)
        self._dim = dim

    @property
    def modality(self) -> Modality:
        return Modality.GENERIC

    @property
    def model_name(self) -> str:
        return f"oracle-colour@{self._dim}"

    def supports(self, cls: str) -> bool:
        return True

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out: list[Embedding | None] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            patch = frame.image[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3]
            if patch.size == 0:
                out.append(None)
                continue
            mean = patch.reshape(-1, 3).mean(axis=0)
            gt = int(self._ids[np.argmin(((self._colours - mean) ** 2).sum(axis=1))])
            vec = np.random.default_rng(gt).standard_normal(self._dim)
            out.append(Embedding.from_raw(vec, self.model_name, Modality.GENERIC))
        return out


def persistent_oracle(config: RecognarConfig) -> IdentityResolver:
    """Persistent resolver with a perfect-appearance oracle (resolver ceiling)."""
    cfg = _with_store(config)
    return build_resolver(cfg, embedders=[OracleColourEmbedder()])
