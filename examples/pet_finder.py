"""Pet finder: "Jack" is enrolled from a few photos; the robot reports whenever it sees
him among other dogs (and where, when it has a pose).

1. Enrol Jack (only embeddings are stored):

       recognar enroll --config configs/scenarios/pet_finder.yaml \\
           --label Jack --class dog photos/jack_*.jpg

2. Look for him:

       python -m examples.pet_finder --source 0 --label Jack

Demo on DogFaceNet (needs data/dogfacenet and the DINOv2 weights, see docs/modules/pet.md):
one dog is enrolled from 4 photos; then its other photos and 40 other dogs are shown.

    python -m examples.pet_finder --demo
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
CONFIG = ROOT / "configs/scenarios/pet_finder.yaml"


@dataclass
class Finder:
    """Reports sightings (``ENROLLED_MATCH``: once per visit) of the pet called ``label``."""

    label: str
    verbose: bool = True
    sightings: list[IdentityEvent] = field(default_factory=list)

    def __call__(self, event: IdentityEvent) -> None:
        obs = event.observation
        if obs.label != self.label:
            return
        self.sightings.append(event)
        if self.verbose:
            where = (
                f"at {np.round(obs.world_position, 1).tolist()} m"
                if obs.world_position is not None
                else f"in camera {obs.camera_id}, box {obs.bbox_xyxy.round().astype(int).tolist()}"
            )
            print(f"t={event.timestamp:.1f}: {self.label} found {where}")


def run(config: RecognarConfig, source: str, label: str) -> Finder:
    finder = Finder(label)
    with Recognar(config) as app:
        app.on(EventType.ENROLLED_MATCH, finder)
        app.run(int(source) if source.isdigit() else source)
    return finder


# --- DogFaceNet demo --------------------------------------------------------------------


def demo_config(workdir: Path) -> RecognarConfig:
    data = load_config(CONFIG).model_dump(mode="json")
    data["gallery"]["path"] = str(workdir / "pets.db")
    data["outputs"] = []
    for emb in data["embedders"]:
        if "weights_path" in emb["options"]:
            emb["options"]["weights_path"] = str(ROOT / emb["options"]["weights_path"])
    return RecognarConfig.model_validate(data)


@dataclass
class DemoResult:
    jack_visits: int
    jack_found: int
    other_visits: int
    others_called_jack: int


def demo(workdir: Path, dogs_root: Path, *, others: int = 40, verbose: bool = True) -> DemoResult:
    dogs = sorted((p for p in dogs_root.iterdir() if p.is_dir()), key=lambda p: int(p.name))
    jack = next(d for d in dogs if len(list(d.glob("*.jpg"))) >= 10)
    photos = sorted(jack.glob("*.jpg"))
    strangers = [d for d in dogs if d != jack][:: max(1, len(dogs) // others)][:others]

    cfg = demo_config(workdir)
    embedders = build_embedders(cfg)
    gallery = SqliteGallery(cfg.gallery)
    res = enroll_photos(cfg, gallery, embedders, "Jack", "dog", photos[:4])
    if verbose:
        print(f"enrolled dog {jack.name} as 'Jack' ({res.gid}), samples {res.samples}")

    visits = [Visit("jack", _img(p)) for p in photos[4:]]
    visits += [Visit(d.name, _img(sorted(d.glob("*.jpg"))[0])) for d in strangers]
    order = np.random.default_rng(0).permutation(len(visits))
    visits = [visits[i] for i in order]
    det = PhotoVisitDetector("dog")
    frames, which = visit_frames(visits, det, t0=100.0)

    finder = Finder("Jack", verbose=verbose)
    resolver = build_resolver(cfg, embedders=embedders, gallery=gallery)
    with Recognar(cfg, detector=det, resolver=resolver, use_config_outputs=False) as app:
        app.on(EventType.ENROLLED_MATCH, finder)
        app.run(FrameList(iter(frames)))

    found = {which[e.timestamp] for e in finder.sightings if e.timestamp in which}
    jack_idx = {i for i, v in enumerate(visits) if v.who == "jack"}
    return DemoResult(
        len(jack_idx), len(found & jack_idx), len(visits) - len(jack_idx), len(found - jack_idx)
    )


def _img(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return np.asarray(img, dtype=np.uint8)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--demo", action="store_true", help="run the DogFaceNet demo")
    p.add_argument("--dogs", default=str(ROOT / "data/dogfacenet/after_4_bis"))
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--source", help="camera index, video file or stream URL")
    p.add_argument("--label", default="Jack")
    args = p.parse_args(argv)
    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            r = demo(Path(tmp), Path(args.dogs))
        print(r)
        return 0
    if not args.source:
        p.error("--source is required (or --demo)")
    run(load_config(args.config), args.source, args.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
