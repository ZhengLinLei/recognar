"""Offline end-to-end benchmark tests on synthetic data."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from eval.datasets.folder import (
    load_folder_dataset,
    parse_market_name,
    split_query_gallery,
)
from eval.datasets.lfw import load_lfw_pairs
from eval.metrics.reid import evaluate_closed_set
from eval.runners import landmark_bench, reid_bench, tracking_bench
from eval.runners.tracking_bench import (
    default_config,
    run_sessions,
    score_sessions,
    synthetic_specs,
)
from eval.synthetic import (
    ScenarioConfig,
    ScriptedTracker,
    SyntheticFrameSource,
    make_scenario,
    synthetic_embeddings,
)

from recognar.core.config import RecognarConfig
from recognar.core.interfaces import Detector, FrameSource
from recognar.core.types import (
    Detection,
    Domain,
    Embedding,
    Frame,
    IdentityObservation,
    Mobility,
    Modality,
    Pose,
    ResolverResult,
)
from recognar.resolver.passthrough import TrackIdResolver

SMALL = ScenarioConfig(num_identities=4, num_sessions=2, frames_per_session=400, visit_frames=20)


def test_synthetic_embeddings_separability() -> None:
    easy, lab, _ = synthetic_embeddings(10, 4, intra_spread=0.1, seed=1)
    hard, _, _ = synthetic_embeddings(10, 4, intra_spread=3.0, inter_spread=0.2, seed=1)
    assert easy.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(easy, axis=1), 1.0, atol=1e-5)
    q = np.arange(0, 40, 4)
    g = np.setdiff1d(np.arange(40), q)
    r_easy = evaluate_closed_set(easy[q], lab[q], easy[g], lab[g])
    r_hard = evaluate_closed_set(hard[q], lab[q], hard[g], lab[g])
    assert r_easy.cmc[1] == 1.0
    assert r_hard.mAP < r_easy.mAP


def test_scenario_and_scripted_tracker() -> None:
    sessions = make_scenario(SMALL)
    assert len(sessions) == 2
    s = sessions[0]
    tracker = ScriptedTracker(gt=s.gt, fps=s.fps, start_time=s.start_time, hidden=s.hidden)
    assert isinstance(tracker, Detector)
    source = SyntheticFrameSource(s)
    assert isinstance(source, FrameSource)
    tracks_per_gt: dict[int, set[int]] = {}
    for frame in source.frames():
        f = tracker.frame_index(frame.timestamp)
        dets = tracker.detect(frame)
        gt_ids = s.gt.ids[(s.gt.frames == f) & ~s.hidden]
        assert len(dets) == len(gt_ids)
        for det, g in zip(dets, gt_ids, strict=True):
            assert det.track_id is not None
            tracks_per_gt.setdefault(int(g), set()).add(det.track_id)
    # each visit (2 per session) gets its own short-term track id
    assert all(len(t) == 2 for t in tracks_per_gt.values())


def test_passthrough_baseline_never_reidentifies(tmp_path: Path) -> None:
    specs = synthetic_specs(SMALL, render=False)
    sessions, index = run_sessions(specs, default_config(), TrackIdResolver)
    metrics = score_sessions(sessions, gap_s=5.0)
    lt = metrics["long_term"]
    assert lt["num_evaluable_reentries"] > 0
    assert lt["reid_after_absence_rate"] == 0.0
    assert lt["false_merge_rate"] == 0.0
    assert metrics["global"]["MOTA"] > 0.8  # boxes are right, only identities are lost
    assert len(index.ids) == lt["num_pred_gids"]


class ColourResolver:
    """Toy persistent resolver: identity = mean colour of the box (state in a shared dict)."""

    def __init__(self, config: RecognarConfig, store: dict[str, np.ndarray]) -> None:
        self._config = config
        self._store = store
        self._first: dict[str, float] = {}

    def resolve(
        self, frame: Frame, pose: Pose | None, detections: Sequence[Detection]
    ) -> ResolverResult:
        out: list[IdentityObservation] = []
        for det in detections:
            cx, cy = (int(v) for v in det.center)
            colour = np.median(frame.image[cy - 2 : cy + 3, cx - 2 : cx + 3].reshape(-1, 3), 0)
            gid = min(
                self._store,
                key=lambda g: float(np.linalg.norm(self._store[g] - colour)),
                default=None,
            )
            if gid is None or np.linalg.norm(self._store[gid] - colour) > 15.0:
                gid = f"obj-{len(self._store):026x}"
                self._store[gid] = colour
            first = self._first.setdefault(gid, frame.timestamp)
            out.append(
                IdentityObservation(
                    gid=gid,
                    cls=det.cls,
                    domain=Domain.PERSON,
                    mobility=Mobility.DYNAMIC,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=1.0,
                    timestamp=frame.timestamp,
                    first_seen=first,
                    last_seen=frame.timestamp,
                    track_id=det.track_id,
                    is_new=first == frame.timestamp,
                )
            )
        return ResolverResult(observations=out)

    def reset(self) -> None:
        self._first.clear()


def test_persistent_resolver_scores_perfect_long_term() -> None:
    store: dict[str, np.ndarray] = {}
    specs = synthetic_specs(SMALL, render=True)
    sessions, _ = run_sessions(specs, default_config(), lambda cfg: ColourResolver(cfg, store))
    metrics = score_sessions(sessions, gap_s=5.0)
    lt = metrics["long_term"]
    assert lt["reid_after_absence_rate"] == 1.0
    assert lt["reid_cross_session_rate"] == 1.0
    assert lt["false_merge_rate"] == 0.0
    assert metrics["global"]["IDF1"] > 0.9  # occluded frames are FN for any resolver


def _read_json(out_dir: Path) -> dict[str, object]:
    files = sorted(out_dir.glob("*.json"))
    assert len(files) == 1 and files[0].with_suffix(".md").is_file()
    data: dict[str, object] = json.loads(files[0].read_text())
    return data


def test_tracking_bench_cli_writes_report(tmp_path: Path) -> None:
    argv = ["--synthetic", "--identities", "3", "--sessions", "2", "--frames", "300"]
    assert tracking_bench.main([*argv, "--no-render", "--out-dir", str(tmp_path)]) == 0
    report = _read_json(tmp_path)
    assert report["benchmark"] == "tracking_bench"
    assert {"timestamp", "git", "config", "metrics"} <= set(report)


def test_reid_bench_synthetic_cli(tmp_path: Path) -> None:
    assert reid_bench.main(["--synthetic", "--ids", "20", "--out-dir", str(tmp_path)]) == 0
    metrics = _read_json(tmp_path)["metrics"]
    assert isinstance(metrics, dict)
    th = metrics["suggested_thresholds"]
    assert 0.0 <= th["reject_threshold"] <= th["accept_threshold"] <= 1.0


def test_landmark_bench_baseline(tmp_path: Path) -> None:
    assert landmark_bench.main(["--passes", "3", "--out-dir", str(tmp_path)]) == 0
    metrics = _read_json(tmp_path)["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["revisit_consistency"] == 1.0
    assert metrics["merges_beyond_distance"] == 0


class MeanColourEmbedder:
    """Embedder over image files: mean BGR colour + a bias, so it is never zero."""

    modality = "generic"
    model_name = "meancolour@1"

    def supports(self, cls: str) -> bool:
        return True

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[object]:
        vec = frame.image.reshape(-1, 3).mean(axis=0) - 128.0
        return [Embedding.from_raw(vec, self.model_name, Modality.GENERIC) for _ in detections]


def test_folder_reid_with_embedder(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    for ident, colour in {"a": (250, 10, 10), "b": (10, 250, 10), "c": (10, 10, 250)}.items():
        (tmp_path / ident).mkdir()
        for k in range(3):
            img = np.clip(np.array(colour) + rng.normal(0, 5, (16, 16, 3)), 0, 255)
            cv2.imwrite(str(tmp_path / ident / f"{k}.png"), img.astype(np.uint8))
    samples, names = load_folder_dataset(tmp_path)
    assert names == ["a", "b", "c"] and len(samples) == 9
    query, gallery = split_query_gallery(samples)
    metrics = reid_bench.run_image_reid(MeanColourEmbedder(), query, gallery, "thing")
    assert metrics["closed_set"]["rank1"] == 1.0
    assert metrics["num_failed"] == 0


def test_market_and_lfw_parsers(tmp_path: Path) -> None:
    assert parse_market_name("0002_c1s1_000451_03.jpg") == (2, 1)
    assert parse_market_name("-1_c3s2_000000_00.jpg") == (-1, 3)
    (tmp_path / "pairs.txt").write_text("1\t2\nAlice 1 2\nAlice 1 Bob 3\n")
    pairs = load_lfw_pairs(tmp_path)
    assert [p.same for p in pairs] == [True, False]
    assert pairs[1].b.name == "Bob_0003.jpg"
