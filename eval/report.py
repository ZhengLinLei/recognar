"""Benchmark reports: one JSON + one Markdown file per run in ``eval/reports/``.

Every report records the benchmark name, UTC timestamp, git commit (and whether the tree
was dirty), the run configuration and the metrics, so numbers can be compared over time.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def git_info(cwd: Path | None = None) -> dict[str, Any]:
    root = cwd or Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def jsonable(value: Any) -> Any:  # noqa: PLR0911
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    if v is None:
        return "-"
    return str(v)


def _flatten(prefix: str, value: Any, out: list[tuple[str, Any]]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out.append((prefix, value))


def to_markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# {report['benchmark']} report", ""]
    lines.append(f"- timestamp: {report['timestamp']}")
    git = report.get("git", {})
    lines.append(f"- git commit: {git.get('commit')} (dirty: {git.get('dirty')})")
    lines.append("")
    for section in ("metrics", "config"):
        lines += [f"## {section.capitalize()}", "", "| key | value |", "|---|---|"]
        flat: list[tuple[str, Any]] = []
        _flatten("", report.get(section, {}), flat)
        for k, v in flat:
            text = _fmt(v) if not isinstance(v, list) else ", ".join(_fmt(x) for x in v)
            lines.append(f"| {k} | {text} |")
        lines.append("")
    return "\n".join(lines)


def build_report(
    benchmark: str, metrics: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_info(),
        "python": platform.python_version(),
        "config": jsonable(config),
        "metrics": jsonable(metrics),
    }


def write_report(
    benchmark: str,
    metrics: Mapping[str, Any],
    config: Mapping[str, Any],
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write ``<benchmark>_<UTC time>.json`` and ``.md``; returns both paths."""
    report = build_report(benchmark, metrics, config)
    target = Path(out_dir) if out_dir is not None else REPORTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    base = target / f"{benchmark}_{stamp}"
    json_path = base.with_suffix(".json")
    md_path = base.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report) + "\n", encoding="utf-8")
    return json_path, md_path
