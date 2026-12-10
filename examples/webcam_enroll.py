"""Webcam demo: recognise people live and enrol strangers on the spot.

Everyone in view gets a box with their persistent id. Strangers are numbered 1-9 on
screen: press the number, type a name, press Enter, and from then on that person is
recognised by name (now and in later runs: the gallery is kept in ``data/webcam.db``).
Enrolment reuses the face samples already collected while the person was in view; no
photos are taken or stored.

    python -m examples.webcam_enroll                  # webcam 0, window
    python -m examples.webcam_enroll --source 1       # another camera
    python -m examples.webcam_enroll --auto           # name every stranger "Person N"
    python -m examples.webcam_enroll --source clip.mp4 --no-window --auto

Keys: 1-9 choose a stranger, letters / Backspace type the name, Enter confirms, Esc
cancels, q quits. Afterwards: ``recognar gallery --config <cfg> list`` / ``delete``
(the default config is written next to the gallery, see ``--gallery``).

Needs the YOLO and YuNet + SFace weights in ``weights/``: ``recognar weights download
person`` (Recognar never downloads them by itself). Faces are biometric data: enrol only
people who agreed (see ``PRIVACY.md``).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recognar.api import Recognar
from recognar.core.config import RecognarConfig, load_config
from recognar.core.interfaces import Detector, FrameSource
from recognar.core.types import EventType, Frame, IdentityEvent, IdentityObservation
from recognar.resolver.builder import build_resolver
from recognar.resolver.identity_resolver import PersistentResolver

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/scenarios/server_room_guard.yaml"
VISIBLE = (
    EventType.NEW_IDENTITY,
    EventType.REAPPEARED,
    EventType.UPDATED,
    EventType.ENROLLED_MATCH,
    EventType.UNKNOWN_PRESENT,
)
MAX_STRANGERS = 9


def webcam_config(gallery: Path, base: Path = CONFIG) -> RecognarConfig:
    """``base`` with an unencrypted gallery at ``gallery``, no outputs and absolute weight
    paths (so the demo runs from any directory)."""
    data = load_config(base).model_dump(mode="json")
    data["gallery"]["path"] = str(gallery)
    data["gallery"]["encrypt"] = False
    data["outputs"] = []
    if not Path(data["detector"]["model"]).is_absolute():
        data["detector"]["model"] = str(ROOT / data["detector"]["model"])
    for emb in data["embedders"]:
        for key, value in emb["options"].items():
            if key.endswith("_path") and not Path(value).is_absolute():
                emb["options"][key] = str(ROOT / value)
    return RecognarConfig.model_validate(data)


@dataclass
class Person:
    gid: str
    box: np.ndarray
    label: str | None
    enrolled: bool
    last_seen: float


@dataclass
class LiveEnroller:
    """Runs Recognar frame by frame, tracks who is in view and enrols strangers."""

    app: Recognar
    resolver: PersistentResolver
    auto: bool = False
    on_enrol: Callable[[str, str], None] | None = None
    visible: dict[str, Person] = field(default_factory=dict)
    naming: str | None = None
    """Gid of the stranger being named (window mode), None otherwise."""
    typed: str = ""
    auto_count: int = 0

    def step(self, frame: Frame) -> list[IdentityEvent]:
        events = self.app.process(frame)
        seen_now: set[str] = set()
        for e in events:
            obs = e.observation
            if e.type in VISIBLE and obs.timestamp == frame.timestamp:
                seen_now.add(obs.gid)
                self.visible[obs.gid] = self._person(obs)
            if e.type is EventType.UNKNOWN_PRESENT and self.auto:
                self._auto_enrol(obs.gid)  # includes people decided after they left
        for gid in [g for g in self.visible if g not in seen_now]:
            del self.visible[gid]  # visible means "in this frame"
        if self.auto:  # strangers whose first face sample arrived after they appeared
            for p in self.strangers():
                self._auto_enrol(p.gid)
        if self.naming is not None and self.naming not in self.visible:
            self.naming, self.typed = None, ""  # they left while being named
        return events

    def strangers(self) -> list[Person]:
        """Visible people without a name who can be enrolled, in a stable on-screen order
        (oldest first)."""
        out = [p for p in self.visible.values() if not p.enrolled and self.enrollable(p.gid)]
        return sorted(out, key=lambda p: p.gid)[:MAX_STRANGERS]

    def enrollable(self, gid: str) -> bool:
        """Only identities with at least one stored sample (a face) can be recognised
        again; someone seen only from behind has none yet."""
        gallery = self.resolver.gallery
        rec = None if gallery is None else gallery.get(gid)
        return rec is not None and rec.num_prototypes > 0

    def enrol(self, gid: str, name: str) -> bool:
        """Name ``gid``; False (nothing changed) if it has no samples yet."""
        gallery = self.resolver.gallery
        assert gallery is not None
        if not self.enrollable(gid):
            return False
        gallery.update(gid, label=name, enrolled=True)
        self.resolver.refresh_identity(gid)
        if gid in self.visible:
            self.visible[gid].label, self.visible[gid].enrolled = name, True
        if self.on_enrol is not None:
            self.on_enrol(gid, name)
        return True

    def _auto_enrol(self, gid: str) -> None:
        rec = self.resolver.gallery.get(gid) if self.resolver.gallery is not None else None
        if rec is None or rec.enrolled or not self.enrollable(gid):
            return
        self.auto_count += 1
        self.enrol(gid, f"Person {self.auto_count}")

    def handle_key(self, key: int) -> bool:
        """Apply one key press (``cv2.waitKey`` code); False means quit."""
        if key < 0:
            return True
        if self.naming is None:
            if key in (ord("q"), 27):
                return False
            if ord("1") <= key <= ord("9"):
                strangers = self.strangers()
                i = key - ord("1")
                if i < len(strangers):
                    self.naming, self.typed = strangers[i].gid, ""
            return True
        if key == 27:  # Esc
            self.naming, self.typed = None, ""
        elif key in (13, 10):  # Enter
            name = self.typed.strip()
            if name:
                self.enrol(self.naming, name)
            self.naming, self.typed = None, ""
        elif key in (8, 127):  # Backspace
            self.typed = self.typed[:-1]
        elif 32 <= key < 127 and len(self.typed) < 32:
            self.typed += chr(key)
        return True

    @staticmethod
    def _person(obs: IdentityObservation) -> Person:
        return Person(obs.gid, obs.bbox_xyxy, obs.label, obs.is_enrolled, obs.timestamp)


# --- drawing --------------------------------------------------------------------------

GREEN, ORANGE, WHITE, BLACK = (60, 200, 60), (0, 140, 255), (255, 255, 255), (0, 0, 0)


def draw(image: np.ndarray, live: LiveEnroller) -> np.ndarray:
    import cv2  # noqa: PLC0415

    out = image.copy()
    number = {p.gid: i + 1 for i, p in enumerate(live.strangers())}
    for p in live.visible.values():
        x1, y1, x2, y2 = (int(v) for v in p.box)
        colour = GREEN if p.enrolled else ORANGE
        if p.enrolled and p.label:
            text = p.label
        elif p.gid in number:
            text = f"[{number[p.gid]}] unknown"
        else:
            text = "unknown (no face)"
        if p.gid == live.naming:
            text = f"name: {live.typed}_"
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), colour, -1)
        cv2.putText(out, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2)
    hint = (
        "type the name, Enter = save, Esc = cancel"
        if live.naming
        else "1-9: enrol a stranger   q: quit"
    )
    (tw, th), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    h = out.shape[0]
    cv2.rectangle(out, (0, h - th - 24), (tw + 20, h), BLACK, -1)
    cv2.putText(out, hint, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    return out


# --- entry point ----------------------------------------------------------------------


def build(
    cfg: RecognarConfig,
    detector: Detector | None = None,
    resolver: PersistentResolver | None = None,
    **kw: Any,
) -> tuple[Recognar, LiveEnroller]:
    if resolver is None:
        built = build_resolver(cfg)
        if not isinstance(built, PersistentResolver):
            raise ValueError("webcam_enroll needs resolver.persistent: true")
        resolver = built
    if resolver.gallery is None:
        raise ValueError("webcam_enroll needs a gallery")
    app = Recognar(cfg, detector=detector, resolver=resolver, use_config_outputs=False)
    return app, LiveEnroller(app, resolver, **kw)


def run(
    source: str,
    cfg: RecognarConfig,
    *,
    window: bool = True,
    auto: bool = False,
    max_frames: int | None = None,
) -> LiveEnroller:
    from recognar.sources.realtime import LatestFrameSource  # noqa: PLC0415
    from recognar.sources.video import open_source  # noqa: PLC0415

    def announce(gid: str, name: str) -> None:
        print(f"enrolled {gid} as {name!r}")

    app, live = build(cfg, auto=auto, on_enrol=announce)
    # A live camera: always process the newest frame (drop the ones that arrived meanwhile).
    # A video file: every frame, so runs on recordings are reproducible.
    raw = open_source(source)
    live_feed = source.isdigit() or "://" in source
    frames: FrameSource = LatestFrameSource(raw) if live_feed else raw
    if window:
        import cv2  # noqa: PLC0415

        cv2.namedWindow("recognar", cv2.WINDOW_NORMAL)
    try:
        for n, frame in enumerate(frames.frames()):
            for e in live.step(frame):
                if e.type in (EventType.ENROLLED_MATCH, EventType.UNKNOWN_PRESENT):
                    who = e.observation.label or "unknown"
                    stamp = time.strftime("%H:%M:%S")
                    print(f"{stamp} {e.type.value:<16} {who:<16} {e.observation.gid}")
            if window:
                cv2.imshow("recognar", draw(frame.image, live))
                if not live.handle_key(cv2.waitKey(1)):
                    break
            if max_frames is not None and n + 1 >= max_frames:
                break
    finally:
        frames.close()
        app.close()
        if window:
            cv2.destroyAllWindows()
    return live


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", default="0", help="camera index, video file or stream URL")
    p.add_argument("--config", default=str(CONFIG), help="base config (face models etc.)")
    p.add_argument("--gallery", default=str(ROOT / "data/webcam.db"))
    p.add_argument("--auto", action="store_true", help='enrol every stranger as "Person N"')
    p.add_argument("--no-window", action="store_true", help="no display (print events only)")
    p.add_argument("--max-frames", type=int)
    args = p.parse_args(argv)

    gallery = Path(args.gallery)
    gallery.parent.mkdir(parents=True, exist_ok=True)
    cfg = webcam_config(gallery, Path(args.config))
    cfg_path = gallery.with_suffix(".yaml")
    cfg_path.write_text(f"gallery: {{path: {gallery}}}\n")  # for `recognar gallery ...`
    try:
        run(args.source, cfg, window=not args.no_window, auto=args.auto, max_frames=args.max_frames)
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"gallery: {gallery}  (recognar gallery --config {cfg_path} list)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
