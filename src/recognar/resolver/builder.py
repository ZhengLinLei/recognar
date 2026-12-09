"""Builds the resolver and its embedders from a ``RecognarConfig``.

Embedder kinds (``RecognarConfig.embedders[*].kind``) and their ``options``:

* ``generic_hist`` - weight-free colour/gradient histogram (``Modality.GENERIC``).
  ``settings``: ``GenericEmbedderSettings`` fields; ``histogram``: ``ColorHistogramSettings``.
* ``face_onnx`` - face detector + recogniser (``Modality.FACE``). ``detector_path``,
  ``detector`` (``scrfd`` | ``yunet``, default ``scrfd``), ``recognizer_path``, ``preset``
  (``arcface`` | ``sface``), ``device``, ``settings``: ``FaceEmbedderSettings`` fields.
* ``body_onnx`` - person ReID (``Modality.BODY``). ``model_path``, ``device``, ``settings``.
* ``pet_onnx`` - pet body (``Modality.PET_BODY``). ``model_path``, ``settings`` (with
  ``model_name``), ``providers``, ``projection_path``.
* ``pet_timm`` - pet body from a timm architecture: ``arch``, ``weights_path``,
  ``settings``, ``device``, ``projection_path``.
* ``"package.module:callable"`` - any factory returning an ``Embedder``, called with
  ``**options`` (e.g. a DINOv2 ``GenericEmbedder``).

Heavy libraries are only imported for the kinds actually configured.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import Any

from recognar.core.config import EmbedderConfig, RecognarConfig
from recognar.core.interfaces import Embedder, Gallery, IdentityResolver, LandmarkMap
from recognar.core.types import Mobility

EmbedderFactory = Callable[..., Embedder]


def _generic_hist(
    settings: dict[str, Any] | None = None, histogram: dict[str, Any] | None = None
) -> Embedder:
    from recognar.embed.generic import (  # noqa: PLC0415
        ColorHistogramBackbone,
        ColorHistogramSettings,
        GenericEmbedder,
        GenericEmbedderSettings,
    )

    return GenericEmbedder(
        backbone=ColorHistogramBackbone(ColorHistogramSettings(**(histogram or {}))),
        settings=GenericEmbedderSettings(**(settings or {})),
    )


def _face_onnx(
    detector_path: str,
    recognizer_path: str,
    detector: str = "scrfd",
    preset: str = "arcface",
    device: str | None = None,
    settings: dict[str, Any] | None = None,
) -> Embedder:
    from recognar.embed.face import (  # noqa: PLC0415
        FaceEmbedder,
        FaceEmbedderSettings,
        OnnxFaceRecognizer,
        ScrfdDetector,
        YuNetDetector,
    )

    det: ScrfdDetector | YuNetDetector
    if detector == "scrfd":
        det = ScrfdDetector(detector_path, device=device)
    elif detector == "yunet":
        det = YuNetDetector(detector_path)
    else:
        raise ValueError(f"unknown face detector {detector!r} (scrfd | yunet)")
    rec = OnnxFaceRecognizer(recognizer_path, device=device, preset=preset)  # type: ignore[arg-type]
    return FaceEmbedder(det, rec, FaceEmbedderSettings(**(settings or {})))


def _body_onnx(
    model_path: str, device: str | None = None, settings: dict[str, Any] | None = None
) -> Embedder:
    from recognar.embed.person_body import (  # noqa: PLC0415
        OnnxReidBackend,
        PersonBodyEmbedder,
        PersonBodySettings,
    )

    return PersonBodyEmbedder(
        OnnxReidBackend(model_path, device=device), PersonBodySettings(**(settings or {}))
    )


def _pet_onnx(
    model_path: str,
    settings: dict[str, Any],
    providers: Sequence[str] | None = None,
    projection_path: str | None = None,
) -> Embedder:
    from recognar.embed.pet import PetBodyEmbedder, PetBodySettings  # noqa: PLC0415

    return PetBodyEmbedder.from_onnx(
        model_path, PetBodySettings(**settings), providers, projection_path
    )


def _pet_timm(
    arch: str,
    weights_path: str,
    settings: dict[str, Any],
    device: str | None = None,
    projection_path: str | None = None,
) -> Embedder:
    from recognar.embed.pet import PetBodyEmbedder, PetBodySettings  # noqa: PLC0415

    return PetBodyEmbedder.from_timm(
        arch, weights_path, PetBodySettings(**settings), device, projection_path
    )


EMBEDDER_KINDS: dict[str, EmbedderFactory] = {
    "generic_hist": _generic_hist,
    "face_onnx": _face_onnx,
    "body_onnx": _body_onnx,
    "pet_onnx": _pet_onnx,
    "pet_timm": _pet_timm,
}


def build_embedder(cfg: EmbedderConfig) -> Embedder:
    factory = EMBEDDER_KINDS.get(cfg.kind)
    if factory is None:
        module, sep, attr = cfg.kind.partition(":")
        if not sep or not attr:
            raise ValueError(
                f"unknown embedder kind {cfg.kind!r}; use one of {sorted(EMBEDDER_KINDS)} "
                "or 'package.module:callable'"
            )
        factory = getattr(importlib.import_module(module), attr)
    try:
        return factory(**cfg.options)
    except TypeError as exc:
        raise ValueError(f"embedder {cfg.kind!r}: bad options: {exc}") from exc


def build_embedders(config: RecognarConfig) -> list[Embedder]:
    return [build_embedder(c) for c in config.embedders]


def build_resolver(
    config: RecognarConfig,
    *,
    embedders: Sequence[Embedder] | None = None,
    gallery: Gallery | None = None,
    landmark_map: LandmarkMap | None = None,
) -> IdentityResolver:
    """The resolver described by ``config`` (persistent unless ``resolver.persistent`` is
    false). Stores not passed in are opened from ``config.gallery`` / ``config.spatial``,
    only when some class needs them."""
    if not config.resolver.persistent:
        from recognar.resolver.passthrough import TrackIdResolver  # noqa: PLC0415

        return TrackIdResolver(config)

    from recognar.resolver.identity_resolver import PersistentResolver  # noqa: PLC0415

    policies = [*config.classes.values()]
    if config.default_policy is not None:
        policies.append(config.default_policy)
    if gallery is None and any(p.mobility is Mobility.DYNAMIC for p in policies):
        from recognar.gallery.sqlite_gallery import SqliteGallery  # noqa: PLC0415

        gallery = SqliteGallery(config.gallery)
    if landmark_map is None and config.needs_pose:
        from recognar.spatial.landmark_map import SqliteLandmarkMap  # noqa: PLC0415

        radius = {c: p.radius_m for c, p in config.classes.items()}
        landmark_map = SqliteLandmarkMap(config.spatial, radius)
    if embedders is None:
        embedders = build_embedders(config)
    calibrations = {}
    # Embedders built from ``config.embedders`` (here or by the caller, in the same order)
    # take the calibration declared next to them; custom embedders use
    # ``resolver.score_calibration``.
    if len(embedders) == len(config.embedders):
        calibrations = {
            emb.model_name: c.calibration
            for emb, c in zip(embedders, config.embedders, strict=True)
            if c.calibration is not None
        }
    return PersistentResolver(config, embedders, gallery, landmark_map, calibrations=calibrations)
