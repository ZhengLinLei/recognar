"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from recognar import __version__
from recognar.core.config import RecognarConfig, SinkConfig, load_config
from recognar.core.interfaces import Detector


def _load(path: str) -> RecognarConfig | None:
    try:
        return load_config(path)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"invalid config {path}:\n{exc}", file=sys.stderr)
        return None


def _cmd_config_check(args: argparse.Namespace) -> int:
    cfg = _load(args.path)
    if cfg is None:
        return 1
    print(f"{args.path}: OK ({len(cfg.classes)} classes, pose required: {cfg.needs_pose})")
    return 0


def build_detector(cfg: RecognarConfig) -> Detector:
    """Detector used by ``recognar run``. Replaced in tests."""
    from recognar.detect.yolo import YoloDetector  # noqa: PLC0415  (heavy import)

    classes = None if cfg.default_policy is not None else list(cfg.classes)
    return YoloDetector(cfg.detector, classes=classes)


def _run_config_problem(cfg: RecognarConfig, args: argparse.Namespace) -> str | None:
    if not cfg.classes and cfg.default_policy is None:
        return "config defines no classes: nothing to identify"
    if cfg.needs_pose and not args.pose:
        return "config has static / semi-static classes: pass --pose (TUM trajectory or GPS CSV)"
    if cfg.needs_pose and cfg.camera.intrinsics is None:
        return "config has static / semi-static classes: set camera.intrinsics"
    return None


def _cmd_run(args: argparse.Namespace) -> int:
    from recognar.core.pipeline import Pipeline  # noqa: PLC0415
    from recognar.outputs.registry import build_sinks  # noqa: PLC0415
    from recognar.resolver.builder import build_resolver  # noqa: PLC0415
    from recognar.sources.pose import camera_intrinsics, open_pose_source  # noqa: PLC0415
    from recognar.sources.video import open_source  # noqa: PLC0415

    cfg = _load(args.config)
    if cfg is None:
        return 1
    problem = _run_config_problem(cfg, args)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    sink_cfgs = (
        (SinkConfig(type="jsonl", options={"path": args.output}),) if args.output else cfg.outputs
    )
    try:
        pose_source = open_pose_source(args.pose, cfg) if args.pose else None
        source = open_source(
            args.source,
            camera_id=args.camera_id,
            intrinsics=camera_intrinsics(cfg),
            max_frames=args.max_frames,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        sinks = build_sinks(sink_cfgs)
    except (OSError, ValueError, ImportError) as exc:
        source.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        resolver = build_resolver(cfg)
    except (OSError, ValueError, ImportError) as exc:
        source.close()
        for sink in sinks:
            sink.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1

    pipeline = Pipeline(cfg, build_detector(cfg), resolver, sinks, pose_source=pose_source)
    try:
        stats = pipeline.run(source)
    except KeyboardInterrupt:
        stats = pipeline.stats
    finally:
        pipeline.close()

    counts = ", ".join(f"{k.value}={v}" for k, v in sorted(stats.events.items()))
    print(
        f"{stats.frames} frames, {stats.detections} detections, {stats.fps:.1f} fps; "
        f"events: {counts or 'none'}",
        file=sys.stderr,
    )
    return 0


def _cmd_enroll(args: argparse.Namespace) -> int:
    from recognar.enroll import enroll_photos  # noqa: PLC0415
    from recognar.gallery.sqlite_gallery import SqliteGallery  # noqa: PLC0415
    from recognar.resolver.builder import build_embedders  # noqa: PLC0415

    cfg = _load(args.config)
    if cfg is None:
        return 1
    try:
        embedders = build_embedders(cfg)
        gallery = SqliteGallery(cfg.gallery)
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        result = enroll_photos(cfg, gallery, embedders, args.label, args.cls, args.photos)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        gallery.close()
    action = "enrolled" if result.created else "added samples to"
    samples = ", ".join(f"{m}: {n}" for m, n in result.samples.items())
    print(f"{action} {result.label!r} ({result.gid}); samples {samples}")
    for name in result.skipped:
        print(f"skipped {name}: no embedding", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recognar")
    parser.add_argument("--version", action="version", version=f"recognar {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("config-check", help="validate a YAML config file")
    check.add_argument("path")
    check.set_defaults(func=_cmd_config_check)

    run = sub.add_parser("run", help="run the pipeline on a video file, camera or stream")
    run.add_argument("--source", required=True, help="video path, camera index or stream URL")
    run.add_argument("--config", default="configs/default.yaml")
    run.add_argument(
        "--output", help="write events as JSONL here ('-' = stdout), overriding config outputs"
    )
    run.add_argument("--camera-id", default="cam0")
    run.add_argument("--max-frames", type=int, default=None)
    run.add_argument(
        "--pose", help="camera/robot poses: TUM trajectory (rtabmap, odometry) or GPS CSV"
    )
    run.set_defaults(func=_cmd_run)

    enr = sub.add_parser("enroll", help="enrol a named identity from reference photos")
    enr.add_argument("--config", default="configs/default.yaml")
    enr.add_argument("--label", required=True, help='name of the identity, e.g. "Jack"')
    enr.add_argument("--class", dest="cls", required=True, help="detector class, e.g. dog")
    enr.add_argument("photos", nargs="+", help="photos showing only that subject")
    enr.set_defaults(func=_cmd_enroll)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
