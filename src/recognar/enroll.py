"""Enrol a named identity ("Jack", the authorised operator) from reference photos.

Each photo should show one subject of class ``cls`` (a person, a dog...). Every embedder
that serves one of the class's modalities embeds it: embedders with ``embed_image`` (the
face embedder finds the most prominent face) use the whole photo that way; the others
treat the whole photo as the detection box. Only embeddings are stored, never the photos.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from recognar.core.config import RecognarConfig
from recognar.core.interfaces import Embedder, Gallery
from recognar.core.types import Detection, Embedding, Frame, ImageArray, Mobility
from recognar.gallery.enrollment import add_enrollment_samples, enroll

PHOTO_MARGIN_PX = 8


@runtime_checkable
class _WholeImageEmbedder(Protocol):
    def embed_image(self, image: ImageArray) -> Embedding | None: ...


@dataclass(slots=True)
class EnrollmentResult:
    gid: str
    label: str
    created: bool
    """False = samples were added to an existing identity with the same label."""

    samples: dict[str, int] = field(default_factory=dict)
    """Embeddings stored per model."""

    skipped: list[str] = field(default_factory=list)
    """Photos that produced no embedding (no face found, unreadable file...)."""


def embed_photo(image: ImageArray, cls: str, embedders: Sequence[Embedder]) -> list[Embedding]:
    """All embeddings of one reference photo of a ``cls`` subject."""
    h, w = image.shape[:2]
    # The subject fills the photo: pad it so the box does not touch the image border
    # (embedders treat a box touching the border as a truncated, less reliable view).
    m = PHOTO_MARGIN_PX
    padded = np.pad(image, ((m, m), (m, m), (0, 0)), mode="edge")
    box = np.array([m, m, m + w, m + h], dtype=np.float64)
    out: list[Embedding] = []
    for emb in embedders:
        if isinstance(emb, _WholeImageEmbedder):
            e = emb.embed_image(image)
        else:
            e = emb.embed(Frame(padded, 0.0), [Detection(box, cls, 1.0)])[0]
        if e is not None:
            out.append(e)
    return out


def enroll_photos(
    config: RecognarConfig,
    gallery: Gallery,
    embedders: Sequence[Embedder],
    label: str,
    cls: str,
    photos: Iterable[ImageArray | str | Path],
    timestamp: float = 0.0,
) -> EnrollmentResult:
    """Embed ``photos`` and store them as the enrolled identity ``label``.

    If an enrolled identity with this label already exists in the class's domain, the
    samples are added to it. Raises ``ValueError`` when the class is not dynamic, no
    embedder serves it, or no photo yields an embedding.
    """
    policy = config.policy_for(cls)
    if policy is None or policy.mobility is not Mobility.DYNAMIC:
        raise ValueError(f"class {cls!r} is not a dynamic class in this config")
    wanted = policy.effective_modalities()
    usable = [e for e in embedders if e.supports(cls) and e.modality in wanted]
    if not usable:
        raise ValueError(
            f"no embedder serves class {cls!r} (modalities {[m.value for m in wanted]})"
        )

    embeddings: list[Embedding] = []
    skipped: list[str] = []
    for i, photo in enumerate(photos):
        name = str(photo) if isinstance(photo, str | Path) else f"#{i}"
        image = _read(photo)
        found = [] if image is None else embed_photo(image, cls, usable)
        if not found:
            skipped.append(name)
        embeddings.extend(found)
    if not embeddings:
        raise ValueError("no photo produced an embedding (is the subject visible?)")

    existing = [r for r in gallery.list(policy.domain) if r.enrolled and r.label == label]
    if existing:
        gid, created = existing[0].gid, False
        add_enrollment_samples(gallery, gid, embeddings, timestamp)
    else:
        gid, created = enroll(gallery, embeddings, policy.domain, label, timestamp), True
    samples: dict[str, int] = {}
    for e in embeddings:
        samples[e.model] = samples.get(e.model, 0) + 1
    return EnrollmentResult(gid, label, created, samples, skipped)


def _read(photo: ImageArray | str | Path) -> ImageArray | None:
    if not isinstance(photo, str | Path):
        return photo
    import cv2  # noqa: PLC0415

    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    return None if img is None else np.asarray(img, dtype=np.uint8)
