"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from recognar import __version__
from recognar.core.config import RecognarConfig, SinkConfig, load_config
from recognar.core.interfaces import Detector, Gallery
from recognar.core.timing import StageStats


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
        detector = build_detector(cfg)  # first: a missing model is the most common error
        resolver = build_resolver(cfg)
    except (OSError, ValueError, ImportError) as exc:
        source.close()
        for sink in sinks:
            sink.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1

    live = None
    if args.realtime:
        from recognar.sources.realtime import LatestFrameSource  # noqa: PLC0415

        live = LatestFrameSource(source, pace=not args.source.isdigit())
    pipeline = Pipeline(cfg, detector, resolver, sinks, pose_source=pose_source)
    try:
        stats = pipeline.run(live if live is not None else source)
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
    if live is not None:
        print(f"real time: {live.read} frames read, {live.dropped} dropped", file=sys.stderr)
    if args.profile:
        print(format_profile(pipeline.profile()), file=sys.stderr)
    return 0


def format_profile(profile: Mapping[str, StageStats]) -> str:
    """Latency table: one row per stage, slowest mean first."""
    rows = sorted(profile.items(), key=lambda kv: -kv[1].mean_ms)
    width = max((len(k) for k in profile), default=5)
    head = f"{'calls':>7}  {'mean':>8}  {'p50':>8}  {'p95':>8}  {'max':>8}  (ms)"
    lines = [f"{'stage':<{width}}  {head}"]
    lines += [
        f"{name:<{width}}  {s.calls:>7}  {s.mean_ms:>8.2f}  {s.p50_ms:>8.2f}  {s.p95_ms:>8.2f}  "
        f"{s.max_ms:>8.2f}"
        for name, s in rows
    ]
    return "\n".join(lines)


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


def _cmd_export(args: argparse.Namespace) -> int:
    from recognar.export import export_timm, export_yolo  # noqa: PLC0415

    try:
        if args.target == "timm":
            r = export_timm(args.arch, args.weights, args.out, img_size=args.img_size)
            print(f"wrote {r.path}")
            if r.min_cosine is not None:
                print(
                    f"check vs PyTorch: min cosine {r.min_cosine:.6f}; CPU ms/img torch "
                    f"{r.torch_ms:.1f}, onnxruntime {r.onnx_ms:.1f}"
                )
                if r.min_cosine < 0.999:
                    print("warning: ONNX output differs from PyTorch", file=sys.stderr)
                    return 1
        else:
            print(f"wrote {export_yolo(args.model, args.format, imgsz=args.imgsz, half=args.half)}")
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_gallery(args: argparse.Namespace) -> int:
    """Inspect and manage stored identities (right of access / erasure)."""
    from recognar.gallery.sqlite_gallery import SqliteGallery  # noqa: PLC0415

    cfg = _load(args.config)
    if cfg is None:
        return 1
    if not cfg.gallery.path.is_file():
        print(f"error: no gallery at {cfg.gallery.path}", file=sys.stderr)
        return 1
    try:
        gallery = SqliteGallery(cfg.gallery)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    action = {"list": _gallery_list, "delete": _gallery_delete, "purge": _gallery_purge}
    try:
        return action[args.action](gallery, cfg, args)
    finally:
        gallery.close()


def _gallery_list(gallery: Gallery, cfg: RecognarConfig, args: argparse.Namespace) -> int:
    records = [r for r in gallery.list() if r.enrolled or not args.enrolled]
    for r in records:
        kind = "enrolled" if r.enrolled else "auto"
        print(
            f"{r.gid}  {r.domain.value:<6}  {kind:<8}  {r.label or '-':<16}  "
            f"samples={r.num_prototypes:<3}  last_seen={r.last_seen:.0f}"
        )
    print(f"{len(records)} identities in {cfg.gallery.path}", file=sys.stderr)
    return 0


def _gallery_delete(gallery: Gallery, cfg: RecognarConfig, args: argparse.Namespace) -> int:
    targets = list(args.gids)
    if args.label:
        targets += [r.gid for r in gallery.list() if r.label == args.label]
    missing = [g for g in targets if gallery.get(g) is None]
    if missing or not targets:
        print(f"error: unknown identity {missing or '(none given)'}", file=sys.stderr)
        return 1
    for gid in targets:
        gallery.delete(gid)
        print(f"deleted {gid} (embeddings erased)")
    return 0


def _gallery_purge(gallery: Gallery, cfg: RecognarConfig, args: argparse.Namespace) -> int:
    import time  # noqa: PLC0415

    from recognar.privacy.retention import purge_stale  # noqa: PLC0415

    days = args.days or cfg.gallery.retention_days
    if days is None:
        print("error: pass --days or set gallery.retention_days", file=sys.stderr)
        return 1
    now = time.time() if args.now is None else args.now
    gids = purge_stale(gallery, now, float(days))
    print(f"forgot {len(gids)} non-enrolled identities not seen for {days} days")
    return 0


def _cmd_weights(args: argparse.Namespace) -> int:
    from recognar import weights  # noqa: PLC0415

    dest = Path(args.dir)
    if args.action == "list":
        print(weights.describe(dest))
        return 0
    try:
        files = weights.resolve(args.names)
        weights.download(files, dest)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _add_weights_parser(sub: Any) -> None:
    wts = sub.add_parser("weights", help="list / download the model weights (explicit only)")
    wts.add_argument("--dir", default="weights", help="where weight files live")
    wact = wts.add_subparsers(dest="action", required=True)
    wact.add_parser("list", help="known weights, licences and whether they are present")
    wd = wact.add_parser("download", help="fetch weights from their publishers (SHA-256 checked)")
    wd.add_argument("names", nargs="+", help="names or groups: person, pet, all, yolo11n, ...")
    wts.set_defaults(func=_cmd_weights)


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
    run.add_argument(
        "--profile", action="store_true", help="print the latency of every stage at the end"
    )
    run.add_argument(
        "--realtime",
        action="store_true",
        help="always process the newest frame and drop older ones (a video file is replayed "
        "at its own frame rate)",
    )
    run.set_defaults(func=_cmd_run)

    enr = sub.add_parser("enroll", help="enrol a named identity from reference photos")
    enr.add_argument("--config", default="configs/default.yaml")
    enr.add_argument("--label", required=True, help='name of the identity, e.g. "Jack"')
    enr.add_argument("--class", dest="cls", required=True, help="detector class, e.g. dog")
    enr.add_argument("photos", nargs="+", help="photos showing only that subject")
    enr.set_defaults(func=_cmd_enroll)

    gal = sub.add_parser("gallery", help="list / delete stored identities, apply retention")
    gal.add_argument("--config", default="configs/default.yaml")
    actions = gal.add_subparsers(dest="action", required=True)
    gl = actions.add_parser("list", help="every stored identity (no biometric data shown)")
    gl.add_argument("--enrolled", action="store_true", help="only enrolled (named) identities")
    gd = actions.add_parser("delete", help="erase identities and all their embeddings")
    gd.add_argument("gids", nargs="*")
    gd.add_argument("--label", help="also delete every identity with this label")
    gp = actions.add_parser("purge", help="forget non-enrolled identities not seen recently")
    gp.add_argument("--days", type=int, help="default: gallery.retention_days")
    gp.add_argument(
        "--now", type=float, help="current time on the robot clock (default: system time)"
    )
    gal.set_defaults(func=_cmd_gallery)

    _add_weights_parser(sub)

    exp = sub.add_parser("export", help="export models for the robot (ONNX / TensorRT)")
    targets = exp.add_subparsers(dest="target", required=True)
    tm = targets.add_parser("timm", help="timm backbone (e.g. DINOv2) -> ONNX, checked vs torch")
    tm.add_argument("--arch", required=True, help="e.g. vit_small_patch14_dinov2.lvd142m")
    tm.add_argument("--weights", required=True, help="local .safetensors / checkpoint")
    tm.add_argument("--out", required=True)
    tm.add_argument("--img-size", type=int, default=224)
    yo = targets.add_parser("yolo", help="Ultralytics detector -> onnx / engine (TensorRT)")
    yo.add_argument("--model", required=True)
    yo.add_argument("--format", default="onnx", help="onnx, engine (on the device), openvino")
    yo.add_argument("--imgsz", type=int, default=640)
    yo.add_argument("--half", action="store_true")
    exp.set_defaults(func=_cmd_export)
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
