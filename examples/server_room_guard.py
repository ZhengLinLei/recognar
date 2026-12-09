"""Server-room guard: exactly one enrolled person is authorised; anybody else raises an
alert (``UNKNOWN_PRESENT``), with their own persistent gid so repeated visits of the same
stranger are recognised as such.

1. Enrol the authorised person from a few photos (only embeddings are stored):

       recognar enroll --config configs/scenarios/server_room_guard.yaml \\
           --label "Operator" --class person photos/*.jpg

2. Guard a camera or a video:

       python -m examples.server_room_guard --source 0

Demo on LFW (needs data/lfw and the YuNet + SFace weights, see docs/modules/person.md):
one person is enrolled from 5 photos; then other photos of them and of 30 strangers are
shown to the camera one by one.

    python -m examples.server_room_guard --demo
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from examples.sim import FrameList, PhotoVisitDetector, Visit, visit_frames
from recognar.api import Recognar
from recognar.core.config import RecognarConfig, load_config
from recognar.core.types import EventType, IdentityEvent
from recognar.enroll import enroll_photos
from recognar.gallery.sqlite_gallery import SqliteGallery
from recognar.resolver.builder import build_embedders, build_resolver

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/scenarios/server_room_guard.yaml"


@dataclass
class Guard:
    """Prints who is in the room; collects alerts."""

    verbose: bool = True
    alerts: list[IdentityEvent] = field(default_factory=list)
    authorised: list[IdentityEvent] = field(default_factory=list)

    def __call__(self, event: IdentityEvent) -> None:
        obs = event.observation
        if obs.cls != "person":
            return
        if event.type is EventType.UNKNOWN_PRESENT:
            self.alerts.append(event)
            self._say(f"ALERT t={event.timestamp:.1f}: unknown person {obs.gid}")
        elif event.type is EventType.ENROLLED_MATCH:
            self.authorised.append(event)
            self._say(f"t={event.timestamp:.1f}: {obs.label} present")

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg)


def run(config: RecognarConfig, source: str) -> Guard:
    guard = Guard()
    with Recognar(config) as app:
        app.on([EventType.UNKNOWN_PRESENT, EventType.ENROLLED_MATCH], guard)
        app.run(int(source) if source.isdigit() else source)
    return guard


# --- LFW demo ---------------------------------------------------------------------------


def demo_config(workdir: Path) -> RecognarConfig:
    data = load_config(CONFIG).model_dump(mode="json")
    data["gallery"]["path"] = str(workdir / "server_room.db")
    data["gallery"]["encrypt"] = False  # the demo has no key configured
    data["outputs"] = []
    for emb in data["embedders"]:
        for key in ("detector_path", "recognizer_path"):
            if key in emb["options"]:
                emb["options"][key] = str(ROOT / emb["options"][key])
    return RecognarConfig.model_validate(data)


@dataclass
class DemoResult:
    authorised_visits: int
    authorised_alerts: int
    """Visits of the enrolled person that raised an alert (false alarms)."""
    stranger_visits: int
    stranger_alerts: int
    """Visits of strangers that raised an alert (should be all of them)."""
    enrolled_label_on_stranger: int
    """Stranger visits labelled as the enrolled person (false accepts)."""


def demo(workdir: Path, lfw: Path, *, strangers: int = 30, verbose: bool = True) -> DemoResult:
    people = sorted(p for p in (lfw / "lfw").iterdir() if p.is_dir())
    owner = max(people, key=lambda p: len(list(p.glob("*.jpg"))))
    photos = sorted(owner.glob("*.jpg"))
    others = [p for p in people if p != owner][:: max(1, len(people) // strangers)][:strangers]

    cfg = demo_config(workdir)
    embedders = build_embedders(cfg)
    gallery = SqliteGallery(cfg.gallery)
    res = enroll_photos(cfg, gallery, embedders, "Operator", "person", photos[:5])
    if verbose:
        print(f"enrolled {owner.name} as 'Operator' ({res.gid}), samples {res.samples}")

    visits = [Visit("owner", _img(p)) for p in photos[5:15]]
    visits += [Visit(p.name, _img(sorted(p.glob("*.jpg"))[0])) for p in others]
    visits = [visits[i] for i in _interleave(len(visits), 10)]
    det = PhotoVisitDetector("person")
    frames, which = visit_frames(visits, det, t0=100.0)

    guard = Guard(verbose=verbose)
    resolver = build_resolver(cfg, embedders=embedders, gallery=gallery)
    with Recognar(cfg, detector=det, resolver=resolver, use_config_outputs=False) as app:
        app.on([EventType.UNKNOWN_PRESENT, EventType.ENROLLED_MATCH], guard)
        app.run(FrameList(iter(frames)))

    alerted = {which[e.observation.timestamp] for e in guard.alerts}
    labelled = {which[e.observation.timestamp] for e in guard.authorised}
    owner_idx = {i for i, v in enumerate(visits) if v.who == "owner"}
    return DemoResult(
        authorised_visits=len(owner_idx),
        authorised_alerts=len(alerted & owner_idx),
        stranger_visits=len(visits) - len(owner_idx),
        stranger_alerts=len(alerted - owner_idx),
        enrolled_label_on_stranger=len(labelled - owner_idx),
    )


def _img(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return np.asarray(img, dtype=np.uint8)


def _interleave(n: int, n_first: int) -> list[int]:
    """Mix the first ``n_first`` indices evenly among the rest."""
    first, rest = list(range(n_first)), list(range(n_first, n))
    step = max(1, len(rest) // max(1, n_first))
    out: list[int] = []
    for i, f in enumerate(first):
        out += [*rest[i * step : (i + 1) * step], f]
    return out + rest[len(first) * step :]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--demo", action="store_true", help="run the LFW demo")
    p.add_argument("--lfw", default=str(ROOT / "data/lfw"))
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--source", help="camera index, video file or stream URL")
    args = p.parse_args(argv)
    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            r = demo(Path(tmp), Path(args.lfw))
        print(r)
        return 0
    if not args.source:
        p.error("--source is required (or --demo)")
    run(load_config(args.config), args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
