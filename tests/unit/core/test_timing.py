from __future__ import annotations

import time

import numpy as np
import pytest

from fakes import InMemoryGallery
from recognar.core.config import ClassPolicy, RecognarConfig
from recognar.core.pipeline import Pipeline
from recognar.core.timing import StageTimer
from recognar.core.types import Detection, Domain, Frame, Mobility, Modality
from recognar.resolver.identity_resolver import PersistentResolver


def test_stage_timer() -> None:
    t = StageTimer(window=3)
    for ms in (1, 2, 3, 4):
        t.add("a", ms / 1000)
    with t.stage("b"):
        time.sleep(0.002)
    s = t.summary()
    assert s["a"].calls == 4 and s["a"].total_s == pytest.approx(0.010)
    assert s["a"].mean_ms == pytest.approx(2.5)
    assert s["a"].p50_ms == pytest.approx(3.0)  # window keeps the last 3 samples
    assert s["a"].max_ms == pytest.approx(4.0)
    assert s["b"].mean_ms >= 2.0
    t.reset()
    assert t.summary() == {}


class OneBox:
    class_names = ("person",)

    def detect(self, frame: Frame) -> list[Detection]:
        return [Detection(np.array([0.0, 0, 10, 20]), "person", 0.9, track_id=1)]

    def reset(self) -> None:
        pass


def test_pipeline_profile_includes_resolver_stages() -> None:
    from fakes import RandomEmbedder  # noqa: PLC0415

    cfg = RecognarConfig(
        classes={
            "person": ClassPolicy(
                mobility=Mobility.DYNAMIC, domain=Domain.PERSON, modalities=(Modality.GENERIC,)
            )
        }
    )
    emb = RandomEmbedder()
    resolver = PersistentResolver(cfg, [emb], InMemoryGallery())
    p = Pipeline(cfg, OneBox(), resolver, [])
    for i in range(5):
        p.step(Frame(np.zeros((30, 30, 3), np.uint8), i * 0.1))
    prof = p.profile()
    assert {"frame", "detect", "pose", "resolve", "emit", "publish"} <= set(prof)
    assert prof["frame"].calls == 5
    assert f"resolve/embed:{emb.model_name}" in prof and "resolve/gallery_query" in prof
