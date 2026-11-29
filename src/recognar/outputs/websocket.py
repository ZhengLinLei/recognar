"""WebSocket server sink (``websockets`` >= 13, imported lazily;
``pip install 'recognar[websocket]'``).

Runs a WebSocket server on a background thread with its own asyncio loop and broadcasts
every event as one JSON text message (``core.events.event_to_dict``) to all connected
clients. ``publish`` never blocks the pipeline: messages are handed to the loop thread
and slow clients are skipped by ``websockets.broadcast`` rather than awaited.

On connect, a client first receives one ``{"type": "snapshot", ...}`` message with the
last event of every identity that is currently visible, so it does not have to wait for
the next change to know the state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import Sequence
from typing import Any

from recognar.core.events import event_to_dict
from recognar.core.types import EventType, IdentityEvent

log = logging.getLogger(__name__)

_STATE_TYPES = {EventType.NEW_IDENTITY, EventType.UPDATED, EventType.REAPPEARED}


def _import_websockets() -> Any:
    try:
        import websockets.asyncio.server as ws_server  # noqa: PLC0415  (optional dependency)
    except ImportError as exc:
        raise ImportError(
            "the 'websocket' output sink needs websockets>=13: pip install 'recognar[websocket]'"
        ) from exc
    return ws_server


class WebSocketSink:
    """Broadcasts identity events to WebSocket clients.

    Args:
        host: bind address. Defaults to loopback so data never leaves the device unless
            explicitly configured (e.g. ``"0.0.0.0"``).
        port: TCP port; ``0`` picks a free one (read it back from ``port``).
        snapshot: send the current visible identities to newly connected clients.
        start_timeout_s: how long to wait for the server to bind.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        snapshot: bool = True,
        start_timeout_s: float = 5.0,
    ) -> None:
        self._ws = _import_websockets()
        self.host = host
        self.port = port
        self.snapshot = snapshot
        self._state: dict[str, dict[str, Any]] = {}
        """Last serialised event per visible gid (only touched on the loop thread)."""

        self._loop = asyncio.new_event_loop()
        self._server: Any = None
        self._stopped: asyncio.Event | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._thread_main, name="recognar-websocket", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(start_timeout_s):
            self.close()
            raise TimeoutError(f"WebSocket server did not start within {start_timeout_s}s")
        if self._error is not None:
            self._thread.join(timeout=start_timeout_s)
            raise OSError(f"cannot start WebSocket server on {host}:{port}: {self._error}")

    # --- loop thread -------------------------------------------------------------

    def _thread_main(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        self._stopped = asyncio.Event()
        async with self._ws.serve(self._handler, self.host, self.port) as server:
            self._server = server
            sockets = list(server.sockets)
            if sockets:
                self.port = int(sockets[0].getsockname()[1])
            log.info("WebSocket sink listening on ws://%s:%d", self.host, self.port)
            self._ready.set()
            await self._stopped.wait()
            server.close()
            await server.wait_closed()

    async def _handler(self, connection: Any) -> None:
        if self.snapshot:
            message = {"type": "snapshot", "identities": list(self._state.values())}
            await connection.send(json.dumps(message, separators=(",", ":")))
        # Clients are receive-only; just wait until they disconnect.
        async for _ in connection:
            pass

    def _broadcast(self, payloads: list[dict[str, Any]]) -> None:
        for payload in payloads:
            ev_type = payload["type"]
            gid = payload["observation"]["gid"]
            if ev_type in _STATE_TYPES:
                self._state[gid] = payload
            elif ev_type == EventType.LOST.value:
                self._state.pop(gid, None)
            if self._server is not None:
                self._ws.broadcast(
                    self._server.connections, json.dumps(payload, separators=(",", ":"))
                )

    # --- pipeline thread --------------------------------------------------------

    @property
    def num_clients(self) -> int:
        return len(self._server.connections) if self._server is not None else 0

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        if self._closed or not events:
            return
        payloads = [event_to_dict(ev) for ev in events]
        try:
            self._loop.call_soon_threadsafe(self._broadcast, payloads)
        except RuntimeError:  # loop already closed
            log.debug("WebSocket loop closed; dropping %d events", len(payloads))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        stopped = self._stopped
        if stopped is not None and self._thread.is_alive():
            with contextlib.suppress(RuntimeError):  # loop already closed
                self._loop.call_soon_threadsafe(stopped.set)
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            log.warning("WebSocket server thread did not stop within 5s")
