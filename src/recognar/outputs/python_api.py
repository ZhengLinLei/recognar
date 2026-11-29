"""In-process sinks for Python clients: callbacks and a thread-safe event queue.

* ``CallbackSink`` calls user functions for every event (optionally only for some event
  types). A failing callback is logged and never breaks the pipeline.
* ``QueueSink`` buffers events in a bounded, thread-safe queue so another thread or an
  asyncio loop can consume them. When full, the oldest event is dropped and counted.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from recognar.core.interfaces import OutputSink
from recognar.core.types import EventType, IdentityEvent

log = logging.getLogger(__name__)

EventCallback = Callable[[IdentityEvent], Any]


def _event_type(value: EventType | str) -> EventType:
    try:
        return EventType(value)
    except ValueError:
        raise ValueError(
            f"unknown event type {value!r}; valid: {[t.value for t in EventType]}"
        ) from None


class CallbackSink:
    """Calls ``callback(event)`` for each event.

    Args:
        callback: called for every event (optional).
        types: restrict ``callback`` to these event types (empty/None = all).

    More callbacks can be attached later with ``on``. Exceptions raised by a callback are
    logged (with traceback) and swallowed so one faulty client cannot stop the pipeline.
    """

    def __init__(
        self,
        callback: EventCallback | None = None,
        types: Sequence[EventType | str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._handlers: list[tuple[frozenset[EventType] | None, EventCallback]] = []
        self.errors = 0
        """Number of callback invocations that raised."""
        self._closed = False
        if callback is not None:
            self.on(types or None, callback)

    def on(
        self,
        types: EventType | str | Sequence[EventType | str] | None,
        callback: EventCallback,
    ) -> EventCallback:
        """Register ``callback`` for one event type, several, or all (``None``).

        Returns the callback so it can be used as ``remove`` handle.
        """
        selected: frozenset[EventType] | None
        if types is None:
            selected = None
        elif isinstance(types, EventType | str):
            selected = frozenset({_event_type(types)})
        else:
            selected = frozenset(_event_type(t) for t in types) or None
        with self._lock:
            self._handlers.append((selected, callback))
        return callback

    def remove(self, callback: EventCallback) -> None:
        """Unregister every registration of ``callback``."""
        with self._lock:
            self._handlers = [(t, cb) for t, cb in self._handlers if cb is not callback]

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        if self._closed:
            return
        with self._lock:
            handlers = list(self._handlers)
        for ev in events:
            for types, cb in handlers:
                if types is not None and ev.type not in types:
                    continue
                try:
                    cb(ev)
                except Exception:
                    self.errors += 1
                    log.exception(
                        "event callback %r failed on %s (%s)",
                        cb,
                        ev.type.value,
                        ev.observation.gid,
                    )

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._handlers.clear()


class QueueClosed(Exception):  # noqa: N818  (reads better than QueueClosedError)
    """Raised by ``QueueSink.get`` once the sink is closed and the queue is empty."""


class QueueSink:
    """Bounded thread-safe event queue with a drop-oldest policy.

    The pipeline thread calls ``publish``; consumers call ``get``/``get_nowait``/
    ``drain``, iterate (blocks until ``close``), or ``await get_async()`` from asyncio.

    Args:
        maxsize: maximum buffered events. When full, the oldest event is discarded and
            ``dropped`` is incremented, so consumers always see the most recent state.
    """

    def __init__(self, maxsize: int = 1000) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self.maxsize = maxsize
        self._items: deque[IdentityEvent] = deque()
        self._cond = threading.Condition()
        self._closed = False
        self.dropped = 0
        """Events discarded because the queue was full."""

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        if not events:
            return
        with self._cond:
            if self._closed:
                return
            for ev in events:
                if len(self._items) >= self.maxsize:
                    self._items.popleft()
                    self.dropped += 1
                self._items.append(ev)
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> IdentityEvent:
        """Next event, waiting up to ``timeout`` seconds (None = forever).

        Raises ``TimeoutError`` on timeout and ``QueueClosed`` when the sink is closed
        and no events remain.
        """
        with self._cond:
            if not self._cond.wait_for(lambda: self._items or self._closed, timeout):
                raise TimeoutError("no event within timeout")
            if self._items:
                return self._items.popleft()
            raise QueueClosed

    def get_nowait(self) -> IdentityEvent | None:
        with self._cond:
            return self._items.popleft() if self._items else None

    def drain(self) -> list[IdentityEvent]:
        """All buffered events, oldest first, emptying the queue."""
        with self._cond:
            items = list(self._items)
            self._items.clear()
            return items

    async def get_async(self, poll_s: float = 0.05) -> IdentityEvent:
        """Asyncio-friendly ``get``: waits in a worker thread without blocking the loop."""
        while True:
            try:
                return await asyncio.to_thread(self.get, poll_s)
            except TimeoutError:
                continue

    def __iter__(self) -> Iterator[IdentityEvent]:
        """Yields events until the sink is closed and drained."""
        while True:
            try:
                yield self.get()
            except QueueClosed:
                return

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def _import_callable(path: str) -> EventCallback:
    """Resolve ``"package.module:function"`` (or ``package.module.function``)."""
    module_name, sep, attr = path.partition(":")
    if not sep:
        module_name, _, attr = path.rpartition(".")
    if not module_name or not attr:
        raise ValueError(f"callback must look like 'package.module:function', got {path!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise ValueError(f"{path!r} is not callable")
    result: EventCallback = obj
    return result


def make_python_sink(
    mode: str = "queue",
    maxsize: int = 1000,
    callback: str | EventCallback | None = None,
    types: Sequence[str] | None = None,
) -> OutputSink:
    """Factory used by the sink registry (``type: python``).

    ``mode: queue`` builds a ``QueueSink`` (retrieve it from ``Recognar.sinks``);
    ``mode: callback`` builds a ``CallbackSink`` whose ``callback`` is a dotted path
    ``"package.module:function"`` (or a callable when built from code).
    """
    if mode == "queue":
        return QueueSink(maxsize=maxsize)
    if mode == "callback":
        if callback is None:
            raise ValueError("python sink in callback mode needs a 'callback' option")
        cb = _import_callable(callback) if isinstance(callback, str) else callback
        return CallbackSink(cb, types=types)
    raise ValueError(f"python sink mode must be 'queue' or 'callback', got {mode!r}")
