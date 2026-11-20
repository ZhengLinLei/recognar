"""Command-line entry point. Subcommands are added by later work packages (run, enroll, ...)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from recognar import __version__
from recognar.core.config import load_config


def _cmd_config_check(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.path)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"invalid config {args.path}:\n{exc}", file=sys.stderr)
        return 1
    print(f"{args.path}: OK ({len(cfg.classes)} classes, pose required: {cfg.needs_pose})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recognar")
    parser.add_argument("--version", action="version", version=f"recognar {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("config-check", help="validate a YAML config file")
    check.add_argument("path")
    check.set_defaults(func=_cmd_config_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
