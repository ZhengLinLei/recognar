"""Long-term identity benchmark: run a ``Pipeline`` over sessions with MOT ground truth.

Each session is one program run (fresh ``Pipeline`` / ``EventEmitter``, and by default a
fresh resolver from the factory, so only what the resolver persists - gallery, landmark map
- survives between sessions, exactly like a robot restart). Emitted events are converted to
MOT predictions (one box per ``new_identity`` / ``updated`` / ``reappeared`` event), gids are
mapped to integers shared by all sessions, and the report contains per-session and global
CLEAR / IDF1 / HOTA plus the long-term identity metrics.

Usage::

    python -m eval.runners.tracking_bench --synthetic                 # offline baseline
    python -m eval.runners.tracking_bench --synthetic --resolver pkg.mod:make_resolver
    python -m eval.runners.tracking_bench --mot-dir eval/datasets/MOT17/train \
        --seqs MOT17-02-FRCNN MOT17-04-FRCNN --detector gt

``--resolver module:callable`` must return an ``IdentityResolver`` when called with the
``RecognarConfig``; it is called once per session, so a resolver that persists state must
keep it in its store (e.g. ``config.gallery.path``) or in a closure.
"""

from __future__ import annotations

import argparse
import importlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics.tracking import (
    MotData,
    Session,
    clear_mot,
    concat_sessions,
    hota,
    identity_metrics,
    long_term_identity,
)
from eval.report import write_report
from eval.synthetic import (
    ScenarioConfig,
    ScriptedTracker,
    SyntheticFrameSource,
    SyntheticSession,
    make_scenario,
)
from recognar.core.config import ClassPolicy, RecognarConfig, ResolverConfig
from recognar.core.interfaces import Detector, FrameSource, IdentityResolver
from recognar.core.pipeline import Pipeline
from recognar.core.types import Domain, EventType, IdentityEvent, Mobility
from recognar.resolver.passthrough import TrackIdResolver

log = logging.getLogger(__name__)

ResolverFactory = Callable[[RecognarConfig], IdentityResolver]

_OBSERVATION_EVENTS = {EventType.NEW_IDENTITY, EventType.UPDATED, EventType.REAPPEARED}


@dataclass
class SessionSpec:
    """One run: a frame source, a detector, and the GT to score against."""

    name: str
    gt: MotData
    fps: float
    start_time: float
    make_source: Callable[[], FrameSource]
    detector: Detector


class GidIndex:
    """Maps gid strings to stable integers shared across sessions (MOT needs ints)."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}

    def __call__(self, gid: str) -> int:
        return self.ids.setdefault(gid, len(self.ids) + 1)


@dataclass
class EventCollector:
    """``OutputSink`` turning observation events into MOT prediction rows."""

    fps: float
    start_time: float
    index: GidIndex
    rows: list[list[float]] = field(default_factory=list)
    _seen: set[tuple[int, int]] = field(default_factory=set)

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        for ev in events:
            if ev.type not in _OBSERVATION_EVENTS:
                continue
            obs = ev.observation
            frame = round((obs.timestamp - self.start_time) * self.fps) + 1
            pid = self.index(obs.gid)
            if (frame, pid) in self._seen:
                continue
            self._seen.add((frame, pid))
            x1, y1, x2, y2 = (float(v) for v in obs.bbox_xyxy)
            rows = [frame, pid, x1, y1, x2 - x1, y2 - y1, obs.confidence, -1, -1]
            self.rows.append(rows)

    def close(self) -> None:
        pass

    def to_mot(self) -> MotData:
        return MotData.from_rows(self.rows)


def default_config() -> RecognarConfig:
    return RecognarConfig(
        classes={"person": ClassPolicy(mobility=Mobility.DYNAMIC, domain=Domain.PERSON)},
        resolver=ResolverConfig(lost_after_s=1.0, reappear_after_s=5.0),
    )


def run_sessions(
    specs: Sequence[SessionSpec],
    config: RecognarConfig,
    resolver_factory: ResolverFactory,
    restart_between_sessions: bool = True,
) -> tuple[list[Session], GidIndex]:
    index = GidIndex()
    sessions: list[Session] = []
    resolver: IdentityResolver | None = None
    for spec in specs:
        if resolver is None or restart_between_sessions:
            resolver = resolver_factory(config)
        else:
            resolver.reset()
        spec.detector.reset()
        sink = EventCollector(spec.fps, spec.start_time, index)
        pipeline = Pipeline(config, spec.detector, resolver, [sink])
        pipeline.run(spec.make_source())
        pipeline.close()
        sessions.append(Session(spec.name, spec.gt, sink.to_mot(), spec.fps, spec.start_time))
    return sessions, index


def score_sessions(
    sessions: Sequence[Session], gap_s: float, iou_threshold: float = 0.5
) -> dict[str, Any]:
    per_session: dict[str, Any] = {}
    for s in sessions:
        per_session[s.name] = {
            **clear_mot(s.gt, s.pred, iou_threshold).as_dict(),
            **identity_metrics(s.gt, s.pred, iou_threshold).as_dict(),
            **hota(s.gt, s.pred).as_dict(),
        }
    gt_all, pred_all = concat_sessions(sessions)
    lt = long_term_identity(sessions, gap_s=gap_s, iou_threshold=iou_threshold)
    return {
        "long_term": lt.as_dict(),
        "global": {
            **clear_mot(gt_all, pred_all, iou_threshold).as_dict(),
            **identity_metrics(gt_all, pred_all, iou_threshold).as_dict(),
            **hota(gt_all, pred_all).as_dict(),
        },
        "per_session": per_session,
    }


def synthetic_specs(
    scenario: ScenarioConfig,
    restart_track_ids: bool = False,
    render: bool = True,
    max_age_frames: int = 10,
) -> list[SessionSpec]:
    specs: list[SessionSpec] = []
    next_track = 1
    for k, s in enumerate(make_scenario(scenario)):
        tracker = ScriptedTracker(
            gt=s.gt,
            fps=s.fps,
            start_time=s.start_time,
            hidden=s.hidden,
            max_age_frames=max_age_frames,
            first_track_id=1 if restart_track_ids else next_track,
        )
        next_track += 10_000  # disjoint id ranges when ids are not restarted

        def make_source(sess: SyntheticSession = s, seed: int = k) -> FrameSource:
            return SyntheticFrameSource(sess, render=render, seed=seed)

        specs.append(SessionSpec(s.name, s.gt, s.fps, s.start_time, make_source, tracker))
    return specs


def load_factory(spec: str) -> ResolverFactory:
    """``"passthrough"`` or ``"package.module:callable"``."""
    if spec == "passthrough":
        return TrackIdResolver
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"resolver must be 'passthrough' or 'module:callable', got {spec!r}")
    factory: ResolverFactory = getattr(importlib.import_module(module), attr)
    return factory


def mot_specs(mot_dir: Path, seqs: Sequence[str], detector: str) -> list[SessionSpec]:
    from eval.datasets.mot import MotSequence  # noqa: PLC0415

    specs: list[SessionSpec] = []
    id_offset = 0
    for k, name in enumerate(seqs):
        seq = MotSequence(mot_dir / name)
        gt = seq.load_gt()
        # different sequences contain different people: keep GT ids disjoint
        gt = gt.with_ids(gt.ids + id_offset)
        id_offset = int(np.max(gt.ids)) + 1 if len(gt) else id_offset
        start = k * 24 * 3600.0
        det: Detector
        if detector == "gt":
            det = ScriptedTracker(gt=gt, fps=seq.fps, start_time=start, first_track_id=1)
        else:
            from recognar.cli import build_detector  # noqa: PLC0415  (heavy, optional)

            det = build_detector(default_config())

        def make_source(s: MotSequence = seq, t: float = start) -> FrameSource:
            return s.frame_source(start_time=t)

        specs.append(SessionSpec(name, gt, seq.fps, start, make_source, det))
    return specs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="offline synthetic sessions")
    src.add_argument("--mot-dir", type=Path, help="MOT split dir (e.g. .../MOT17/train)")
    p.add_argument("--seqs", nargs="*", default=[], help="sequence names inside --mot-dir")
    p.add_argument("--detector", choices=["gt", "yolo"], default="gt")
    p.add_argument("--resolver", default="passthrough", help="'passthrough' or module:callable")
    p.add_argument("--no-restart", action="store_true", help="reuse one resolver (reset only)")
    p.add_argument("--gap-s", type=float, default=5.0, help="absence that defines a re-entry")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--identities", type=int, default=6)
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--restart-track-ids", action="store_true", help="tracker ids restart at 1")
    p.add_argument("--no-render", action="store_true", help="black frames (faster)")
    p.add_argument("--out-dir", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = default_config()
    run_cfg: dict[str, Any] = {
        "resolver": args.resolver,
        "restart_between_sessions": not args.no_restart,
        "gap_s": args.gap_s,
        "iou_threshold": args.iou,
        "recognar_config": config.model_dump(mode="json"),
    }
    if args.synthetic:
        scenario = ScenarioConfig(
            num_identities=args.identities,
            num_sessions=args.sessions,
            frames_per_session=args.frames,
            seed=args.seed,
        )
        specs = synthetic_specs(scenario, args.restart_track_ids, render=not args.no_render)
        run_cfg["source"] = "synthetic"
        run_cfg["scenario"] = scenario.__dict__
        run_cfg["restart_track_ids"] = args.restart_track_ids
    else:
        if not args.seqs:
            raise SystemExit("--seqs is required with --mot-dir")
        specs = mot_specs(args.mot_dir, args.seqs, args.detector)
        run_cfg.update(source=str(args.mot_dir), seqs=args.seqs, detector=args.detector)

    sessions, index = run_sessions(specs, config, load_factory(args.resolver), not args.no_restart)
    metrics = score_sessions(sessions, args.gap_s, args.iou)
    metrics["num_gids"] = len(index.ids)
    json_path, md_path = write_report("tracking_bench", metrics, run_cfg, args.out_dir)
    lt = metrics["long_term"]
    print(
        f"reid_after_absence={lt['reid_after_absence_rate']:.3f} "
        f"(within={lt['reid_within_session_rate']}, cross={lt['reid_cross_session_rate']}) "
        f"false_merge={lt['false_merge_rate']:.3f} IDF1={metrics['global']['IDF1']:.3f}"
    )
    print(f"report: {json_path}\n        {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
