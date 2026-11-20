"""Global identity (gid) generation.

A gid is ``<prefix>-<26 hex chars>``: a short, readable prefix for the domain or
mobility plus a time-ordered random suffix, so ids sort roughly by creation time.
Examples: ``per-0193c1f2a4b07e3d9f1c2a4b5d``, ``lmk-0193c1f2a4b0...``.
"""

from __future__ import annotations

import os
import re
import time

from recognar.core.types import Domain

PREFIXES: dict[Domain, str] = {
    Domain.PERSON: "per",
    Domain.PET: "pet",
    Domain.OBJECT: "obj",
}
LANDMARK_PREFIX = "lmk"

_GID_RE = re.compile(r"^(per|pet|obj|lmk)-[0-9a-f]{26}$")


def _suffix() -> str:
    millis = time.time_ns() // 1_000_000
    return f"{millis:012x}{os.urandom(7).hex()}"


def new_gid(domain: Domain) -> str:
    """New gid for a dynamic identity."""
    return f"{PREFIXES[domain]}-{_suffix()}"


def new_landmark_gid() -> str:
    """New gid for a static / semi-static landmark."""
    return f"{LANDMARK_PREFIX}-{_suffix()}"


def is_valid_gid(gid: str) -> bool:
    return bool(_GID_RE.match(gid))
