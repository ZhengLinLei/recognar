"""Interactive window shared by the examples: what the robot sees, who it is, and where.

Layout: the camera view with a box per identity (name or short gid, state), a top-down
map of identities with a world position plus the robot's trail (spatial scenarios), and
the latest events. Keys: ``space`` pause / resume, ``n`` one frame while paused,
``+`` / ``-`` faster / slower, ``q`` or ``Esc`` quit.

Use it by wrapping the frame source and passing the viewer as ``on_events``::

    viewer = Viewer("pet finder")
    app.run(viewer.wrap(source), on_events=viewer)
    viewer.close()

The pipeline calls ``on_events`` only for frames that produced events, so the viewer
draws each frame when the next one is requested (and the last one on ``close``).
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from recognar.api import Recognar
from recognar.core.config import RecognarConfig
from recognar.core.interfaces import Detector, FrameSource, PoseSource
from recognar.core.types import Detection, EventType, Frame, IdentityEvent, IdentityObservation

VIEW_H = 480
PANEL_W = 440
MAP_H = 300
STATUS_H = 28
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX

GREEN, ORANGE, BLUE = (60, 200, 60), (0, 140, 255), (230, 160, 40)
GREY, RED = (140, 140, 140), (40, 40, 230)
WHITE, BLACK, PANEL = (255, 255, 255), (0, 0, 0), (32, 32, 32)
EVENT_COLOUR = {
    EventType.ENROLLED_MATCH: GREEN,
    EventType.UNKNOWN_PRESENT: ORANGE,
    EventType.NEW_IDENTITY: (0, 220, 255),
    EventType.REAPPEARED: BLUE,
    EventType.STATE_CHANGED: RED,
    EventType.LOST: GREY,
}


@dataclass
class _Place:
    xy: tuple[float, float]
    obs: IdentityObservation


def tag(obs: IdentityObservation) -> str:
    """Compact map label: ``label``, or class initials + 4 gid characters ("tl 9638")."""
    if obs.label:
        return obs.label
    words = obs.cls.split()
    kind = "".join(w[0] for w in words) if len(words) > 1 else obs.cls
    return f"{kind} {obs.gid[-4:]}"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def short(obs: IdentityObservation) -> str:
    """``label`` if named, else class + the last 5 characters of the gid."""
    return obs.label or f"{obs.cls} ..{obs.gid[-5:]}"


def colour_of(obs: IdentityObservation) -> tuple[int, int, int]:
    if obs.state is not None:
        return {"active": BLUE, "not_seen": GREY, "gone": RED}.get(str(obs.state.value), BLUE)
    return GREEN if obs.is_enrolled else ORANGE


class Viewer:
    """Window for one example run (several runs may share it, e.g. one per day)."""

    def __init__(
        self,
        title: str,
        *,
        pose_source: PoseSource | None = None,
        delay_ms: int = 30,
        paused: bool = False,
        enabled: bool = True,
    ) -> None:
        self.title = title
        self.pose_source = pose_source
        self.delay_ms = delay_ms
        self.paused = paused
        self.enabled = enabled
        self.synthetic = False
        """Set by scripted demos: blank frames are drawn as a grey "synthetic camera"."""
        self.quit = False
        self.note = ""
        self._reference: tuple[np.ndarray, str, str] | None = None
        """(photo, caption while waiting, caption while highlighted)."""
        self._banner: tuple[str, tuple[int, int, int], float] | None = None
        """(text, colour, until timestamp)."""
        self._ref_found_until = -1.0
        """Extra text for the status bar (e.g. "day 2")."""
        self._frame: Frame | None = None
        self._boxes: dict[str, IdentityObservation] = {}
        self._log: deque[tuple[str, tuple[int, int, int]]] = deque(maxlen=14)
        self._places: dict[str, _Place] = {}
        self._trail: list[tuple[float, float, float] | None] = []
        """Robot (x, y, yaw) per frame; None separates runs (e.g. days)."""
        self._dets: list[Detection] = []
        self._frames = 0
        self._window = False

    # --- hooks for Recognar.run -------------------------------------------------------

    def wrap(self, source: FrameSource) -> FrameSource:
        """``source`` drawn frame by frame; stops early when the user quits."""
        return _Wrapped(self, source)

    def __call__(self, events: list[IdentityEvent]) -> None:
        """``on_events``: remember what to draw for the current frame."""
        t = None if self._frame is None else self._frame.timestamp
        for e in events:
            obs = e.observation
            if obs.world_position is not None:
                p = np.asarray(obs.world_position, dtype=float)
                self._places[obs.gid] = _Place((float(p[0]), float(p[1])), obs)
            if e.type is EventType.LOST:
                self._boxes.pop(obs.gid, None)
            elif obs.timestamp == t:
                self._boxes[obs.gid] = obs
            if e.type is not EventType.UPDATED:
                text = f"{e.timestamp:8.1f}  {e.type.value:<15} {short(obs)}"
                if e.type is EventType.STATE_CHANGED and obs.state is not None:
                    text += f" -> {obs.state.value}"
                self._log.appendleft((text, EVENT_COLOUR.get(e.type, WHITE)))

    def set_reference(
        self,
        image: np.ndarray,
        name: str,
        *,
        idle: str = "looking for {name}",
        found: str = "{name}: FOUND",
    ) -> None:
        """Show ``image`` (e.g. the photo of who we are looking for) in a corner, captioned
        ``idle``, or ``found`` while an :meth:`announce` highlights it."""
        self._reference = (image, idle.format(name=name), found.format(name=name))

    def announce(
        self,
        text: str,
        colour: tuple[int, int, int] = GREEN,
        seconds: float = 2.0,
        *,
        highlight: bool = True,
    ) -> None:
        """Big banner over the camera view for ``seconds`` of stream time; also logged.
        ``highlight``: also mark the reference photo as found while it is shown."""
        t = 0.0 if self._frame is None else self._frame.timestamp
        self._banner = (text, colour, t + seconds)
        if highlight:
            self._ref_found_until = t + seconds
        self.log(text, colour)

    def log(self, text: str, colour: tuple[int, int, int] = WHITE) -> None:
        """Add a line of the example's own (e.g. "ALERT") to the event list."""
        self._log.appendleft((text, colour))

    def close(self) -> None:
        if self._frame is not None and not self.quit:
            self._show(final=True)
        if self._window:
            import cv2  # noqa: PLC0415

            cv2.destroyWindow(self.title)
            cv2.waitKey(1)
            self._window = False

    # --- drawing ----------------------------------------------------------------------

    def _start_frame(self, frame: Frame) -> None:
        if self._frame is not None:
            self._show()
        self._frame = frame
        self._frames += 1
        self._boxes = {}  # only identities observed in this frame are drawn
        self._dets = []
        if self.pose_source is not None:
            pose = self.pose_source.pose_at(frame.timestamp)
            if pose is not None:
                T = np.asarray(pose.T_world_cam)
                fwd = T[:3, 2]  # camera optical axis in the world
                yaw = float(np.arctan2(fwd[1], fwd[0]))
                self._trail.append((float(T[0, 3]), float(T[1, 3]), yaw))

    def new_run(self, note: str, pose_source: PoseSource | None = None) -> None:
        """A new patrol / lap / day: break the robot's trail and label the status bar."""
        self.note, self.pose_source = note, pose_source
        if self._trail and self._trail[-1] is not None:
            self._trail.append(None)
        self.log(f"--- {note}")

    def watch(self, app: Recognar) -> None:
        """Also draw detections still being identified (they produce no events yet)."""
        if not isinstance(app.pipeline.detector, _WatchedDetector):
            app.pipeline.detector = _WatchedDetector(self, app.pipeline.detector)

    def render(self) -> np.ndarray:
        """The full window image for the current frame."""
        import cv2  # noqa: PLC0415

        assert self._frame is not None
        view = self._camera(cv2, self._frame)
        panel = np.full((VIEW_H, PANEL_W, 3), PANEL, np.uint8)
        top = 0
        if self._places or self._trail:
            panel[:MAP_H] = self._map(cv2)
            top = MAP_H
        self._events(cv2, panel, top)
        body = np.hstack([view, panel])
        status = np.full((STATUS_H, body.shape[1], 3), BLACK, np.uint8)
        state = "PAUSED (space resume, n step)" if self.paused else "space pause"
        text = (
            f"{self.title}  {self.note}  frame {self._frames}  t={self._frame.timestamp:.1f}"
            f"   {state}   +/- speed ({self.delay_ms} ms)   q quit"
        )
        cv2.putText(status, text, (8, 19), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        return np.vstack([body, status])

    def _camera(self, cv2: Any, frame: Frame) -> np.ndarray:
        img = frame.image
        if self.synthetic and not img.any():  # scripted scenario: no real image
            img = np.full_like(img, 48)
            cv2.putText(img, "synthetic camera", (10, 24), FONT, 0.6, GREY, 1, cv2.LINE_AA)
        scale = VIEW_H / img.shape[0]
        width = max(1, round(img.shape[1] * scale))
        out = cv2.resize(img, (width, VIEW_H))
        labels: list[tuple[int, int, int, int]] = []
        decided = [o.bbox_xyxy for o in self._boxes.values()]
        for det in self._dets:
            if any(_iou(det.bbox_xyxy, b) > 0.5 for b in decided):
                continue
            x1, y1, x2, y2 = (int(v * scale) for v in det.bbox_xyxy)
            cv2.rectangle(out, (x1, y1), (x2, y2), WHITE, 1)
            self._label(cv2, out, "identifying...", (x1, y1, x2, y2), WHITE, labels)
        for obs in self._boxes.values():
            x1, y1, x2, y2 = (int(v * scale) for v in obs.bbox_xyxy)
            col = colour_of(obs)
            text = short(obs)
            if obs.state is not None and obs.state.value != "active":
                text += f" ({obs.state.value})"
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            self._label(cv2, out, text, (x1, y1, x2, y2), col, labels)
        t = frame.timestamp
        if self._reference is not None:
            self._draw_reference(cv2, out, found=t <= self._ref_found_until)
        if self._banner is not None and t <= self._banner[2]:
            text, col, _ = self._banner
            (tw, th), _ = cv2.getTextSize(text, FONT, 1.1, 2)
            x, y = max(0, (out.shape[1] - tw) // 2), VIEW_H - 40
            cv2.rectangle(out, (x - 14, y - th - 14), (x + tw + 14, y + 14), col, -1)
            cv2.putText(out, text, (x, y), FONT, 1.1, BLACK, 2, cv2.LINE_AA)
        return np.asarray(out)

    def _draw_reference(self, cv2: Any, out: np.ndarray, *, found: bool) -> None:
        assert self._reference is not None
        image, idle, found_text = self._reference
        side = 130
        h, w = image.shape[:2]
        k = side / max(h, w)
        thumb = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))))
        th_, tw_ = thumb.shape[:2]
        x0, y0 = out.shape[1] - tw_ - 10, 10
        if x0 < 0 or y0 + th_ + 22 > out.shape[0]:
            return
        border = GREEN if found else WHITE
        cv2.rectangle(out, (x0 - 4, y0 - 4), (x0 + tw_ + 4, y0 + th_ + 22), border, -1)
        out[y0 : y0 + th_, x0 : x0 + tw_] = thumb
        text = found_text if found else idle
        cv2.putText(out, text, (x0, y0 + th_ + 15), FONT, 0.45, BLACK, 1, cv2.LINE_AA)

    @staticmethod
    def _label(
        cv2: Any,
        out: np.ndarray,
        text: str,
        box: tuple[int, int, int, int],
        col: tuple[int, int, int],
        used: list[tuple[int, int, int, int]],
    ) -> None:
        """Label above the box, or below it / further down if that spot is taken."""
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
        x1, y1, _, y2 = box
        h = th + 6
        for top in (y1 - h, y2, y2 + h, y2 + 2 * h, y1 - 2 * h):
            rect = (x1, max(0, top), x1 + tw + 6, max(0, top) + h)
            if not any(_overlap(rect, r) for r in used):
                break
        used.append(rect)
        cv2.rectangle(out, rect[:2], rect[2:], col, -1)
        cv2.putText(out, text, (rect[0] + 3, rect[3] - 4), FONT, 0.5, BLACK, 1, cv2.LINE_AA)

    def _map(self, cv2: Any) -> np.ndarray:
        m = np.full((MAP_H, PANEL_W, 3), (24, 24, 24), np.uint8)
        trail = [p for p in self._trail if p is not None]
        pts = [p.xy for p in self._places.values()] + [(x, y) for x, y, _ in trail]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        span = max(x1 - x0, y1 - y0, 10.0) * 1.15
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = (min(PANEL_W, MAP_H) - 20) / span

        def px(x: float, y: float) -> tuple[int, int]:
            return int(PANEL_W / 2 + (x - cx) * s), int(MAP_H / 2 - (y - cy) * s)

        step = 10.0 ** np.floor(np.log10(span / 2))
        for g in np.arange(np.floor((cx - span) / step) * step, cx + span, step):
            cv2.line(m, px(g, cy - span), px(g, cy + span), (45, 45, 45), 1)
        for g in np.arange(np.floor((cy - span) / step) * step, cy + span, step):
            cv2.line(m, px(cx - span, g), px(cx + span, g), (45, 45, 45), 1)
        for a, b in zip(self._trail, self._trail[1:], strict=False):
            if a is not None and b is not None:
                cv2.line(m, px(a[0], a[1]), px(b[0], b[1]), (90, 90, 90), 1)
        used: list[tuple[int, int, int, int]] = []
        for place in self._places.values():
            p = px(*place.xy)
            cv2.circle(m, p, 6, colour_of(place.obs), -1)
            used.append((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6))
        for place in self._places.values():
            p = px(*place.xy)
            text = tag(place.obs)
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.4, 1)
            for dx, dy in ((8, 4), (-tw - 8, 4), (-tw // 2, -10), (-tw // 2, th + 12), (8, th + 8)):
                x, y = p[0] + dx, p[1] + dy
                rect = (x, y - th, x + tw, y + 2)
                if not any(_overlap(rect, r) for r in used):
                    break
            used.append(rect)
            cv2.putText(m, text, (x, y), FONT, 0.4, WHITE, 1, cv2.LINE_AA)
        if self._trail and self._trail[-1] is not None:
            rx, ry, yaw = self._trail[-1]
            c = np.array(px(rx, ry))
            tri = [c + 10 * np.array([np.cos(yaw + a), -np.sin(yaw + a)]) for a in (0, 2.5, -2.5)]
            cv2.fillPoly(m, [np.array(tri, np.int32)], (0, 220, 255))
        cv2.putText(m, f"map (grid {step:g} m)", (8, 18), FONT, 0.45, GREY, 1, cv2.LINE_AA)
        return m

    def _events(self, cv2: Any, panel: np.ndarray, top: int) -> None:
        cv2.putText(panel, "events", (8, top + 20), FONT, 0.5, GREY, 1, cv2.LINE_AA)
        y = top + 42
        for text, col in self._log:
            if y > VIEW_H - 6:
                break
            cv2.putText(panel, text[:52], (8, y), FONT, 0.42, col, 1, cv2.LINE_AA)
            y += 18

    # --- window and keys ----------------------------------------------------------------

    def _show(self, final: bool = False) -> None:
        if not self.enabled:
            return
        import cv2  # noqa: PLC0415

        if not self._window:
            cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
            self._window = True
        cv2.imshow(self.title, self.render())
        if final:  # keep the last frame until the user closes it
            self.note += "  (finished: press any key)"
            cv2.imshow(self.title, self.render())
            cv2.waitKey(0)
            return
        self._keys(cv2.waitKey(1 if not self.paused else 50))
        while self.paused and not self.quit and not self._step:
            self._keys(cv2.waitKey(50))
        self._step = False
        if not self.paused and self.delay_ms > 1:
            self._keys(cv2.waitKey(self.delay_ms))

    _step = False

    def _keys(self, key: int) -> None:
        key &= 0xFF
        if key in (ord("q"), 27):
            self.quit = True
        elif key == ord(" "):
            self.paused = not self.paused
        elif key == ord("n") and self.paused:
            self._step = True
        elif key in (ord("+"), ord("=")):
            self.delay_ms = max(1, self.delay_ms // 2)
        elif key == ord("-"):
            self.delay_ms = min(1000, self.delay_ms * 2)


class _WatchedDetector:
    """Passes detections through and keeps the latest ones for drawing."""

    def __init__(self, viewer: Viewer, inner: Detector) -> None:
        self.viewer, self.inner = viewer, inner

    @property
    def class_names(self) -> Sequence[str]:
        return self.inner.class_names

    def detect(self, frame: Frame) -> list[Detection]:
        dets = list(self.inner.detect(frame))
        self.viewer._dets = dets
        return dets

    def reset(self) -> None:
        self.inner.reset()


class _Wrapped:
    def __init__(self, viewer: Viewer, source: FrameSource) -> None:
        self.viewer, self.source = viewer, source

    def frames(self) -> Iterator[Frame]:
        for frame in self.source.frames():
            self.viewer._start_frame(frame)
            if self.viewer.quit:
                return
            yield frame

    def close(self) -> None:
        self.source.close()


EventsCallback = Callable[[list[IdentityEvent]], None]


def attach(
    viewer: Viewer | None,
    app: Recognar,
    source: FrameSource,
    *callbacks: EventsCallback | None,
) -> tuple[FrameSource, EventsCallback | None]:
    """``(source, on_events)`` for ``app.run``: through ``viewer`` when there is one (which
    also watches ``app``'s detector), plus the example's own callbacks."""
    if viewer is not None:
        viewer.watch(app)
    hooks = [c for c in (viewer, *callbacks) if c is not None]
    if not hooks:
        return source, None

    def on_events(events: list[IdentityEvent]) -> None:
        for hook in hooks:
            hook(events)

    return (source if viewer is None else viewer.wrap(source)), on_events


def open_frames(config: RecognarConfig, source: str) -> FrameSource:
    """A camera index, video file or stream URL as a ``FrameSource``."""
    from recognar.sources.pose import camera_intrinsics  # noqa: PLC0415
    from recognar.sources.video import open_source  # noqa: PLC0415

    return open_source(source, intrinsics=camera_intrinsics(config))


def add_window_args(parser: argparse.ArgumentParser) -> None:
    """``--no-window`` and ``--paused`` for an example's argparse parser."""
    parser.add_argument("--no-window", action="store_true", help="text output only")
    parser.add_argument("--paused", action="store_true", help="start paused (space to play)")


def viewers_enabled(args: argparse.Namespace) -> bool:
    return not bool(getattr(args, "no_window", False))


__all__: Sequence[str] = (
    "Viewer",
    "add_window_args",
    "attach",
    "colour_of",
    "open_frames",
    "short",
    "viewers_enabled",
)
