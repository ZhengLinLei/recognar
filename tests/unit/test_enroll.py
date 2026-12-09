from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from fakes import InMemoryGallery
from recognar.core.config import ClassPolicy, RecognarConfig
from recognar.core.types import Detection, Domain, Embedding, Frame, Mobility, Modality
from recognar.enroll import PHOTO_MARGIN_PX, enroll_photos


class MeanColourEmbedder:
    """Embeds the mean colour of the box; records the boxes it saw."""

    def __init__(self, modality: Modality = Modality.PET_BODY) -> None:
        self._modality = modality
        self.boxes: list[np.ndarray] = []

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def model_name(self) -> str:
        return "mean-colour"

    def supports(self, cls: str) -> bool:
        return cls == "dog"

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out: list[Embedding | None] = []
        for d in detections:
            self.boxes.append(d.bbox_xyxy)
            x1, y1, x2, y2 = (int(v) for v in d.bbox_xyxy)
            mean = frame.image[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0) + 1.0
            out.append(Embedding.from_raw(mean, self.model_name, self._modality))
        return out


class WholeImageFaceEmbedder(MeanColourEmbedder):
    def __init__(self) -> None:
        super().__init__(Modality.FACE)

    def supports(self, cls: str) -> bool:
        return cls == "person"

    def embed_image(self, image: np.ndarray) -> Embedding | None:
        if image.max() == 0:
            return None  # "no face found"
        return Embedding.from_raw(image.reshape(-1, 3).mean(axis=0), "face", Modality.FACE)


def cfg() -> RecognarConfig:
    return RecognarConfig(
        classes={
            "dog": ClassPolicy(mobility=Mobility.DYNAMIC, domain=Domain.PET),
            "person": ClassPolicy(
                mobility=Mobility.DYNAMIC, domain=Domain.PERSON, modalities=(Modality.FACE,)
            ),
            "traffic light": ClassPolicy(mobility=Mobility.STATIC),
        }
    )


def photo(colour: tuple[int, int, int]) -> np.ndarray:
    return np.full((40, 30, 3), colour, np.uint8)


def test_enrols_from_photos_keeping_the_box_off_the_border() -> None:
    gallery, emb = InMemoryGallery(), MeanColourEmbedder()
    res = enroll_photos(cfg(), gallery, [emb], "Jack", "dog", [photo((10, 200, 30))] * 3)
    assert res.created and res.samples == {"mean-colour": 3} and not res.skipped
    rec = gallery.get(res.gid)
    assert rec is not None and rec.enrolled and rec.label == "Jack" and rec.domain is Domain.PET
    m = PHOTO_MARGIN_PX
    assert np.allclose(emb.boxes[0], [m, m, m + 30, m + 40])


def test_same_label_adds_samples_to_the_existing_identity() -> None:
    gallery, emb = InMemoryGallery(), MeanColourEmbedder()
    first = enroll_photos(cfg(), gallery, [emb], "Jack", "dog", [photo((1, 2, 3))])
    again = enroll_photos(cfg(), gallery, [emb], "Jack", "dog", [photo((1, 2, 3))])
    assert not again.created and again.gid == first.gid and len(gallery.list()) == 1


def test_whole_image_embedders_and_skipped_photos(tmp_path: object) -> None:
    gallery, face = InMemoryGallery(), WholeImageFaceEmbedder()
    photos = [photo((50, 60, 70)), photo((0, 0, 0)), "missing.jpg"]
    res = enroll_photos(cfg(), gallery, [face, MeanColourEmbedder()], "Ana", "person", photos)
    assert res.samples == {"face": 1}  # the pet embedder does not serve people
    assert res.skipped == ["#1", "missing.jpg"]
    assert face.boxes == []  # embed_image was used, not embed


def test_errors() -> None:
    gallery = InMemoryGallery()
    with pytest.raises(ValueError, match="not a dynamic class"):
        enroll_photos(
            cfg(), gallery, [MeanColourEmbedder()], "x", "traffic light", [photo((1, 1, 1))]
        )
    with pytest.raises(ValueError, match="no embedder serves"):
        enroll_photos(cfg(), gallery, [MeanColourEmbedder()], "x", "person", [photo((1, 1, 1))])
    with pytest.raises(ValueError, match="no photo produced"):
        enroll_photos(cfg(), gallery, [WholeImageFaceEmbedder()], "x", "person", [photo((0, 0, 0))])
    assert gallery.list() == []
