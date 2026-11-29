"""MQTT sink (paho-mqtt >= 2, imported lazily; ``pip install 'recognar[mqtt]'``).

Every event is published as JSON (``core.events.event_to_dict``) to a topic built from a
template. Publishing never blocks the pipeline: paho's network loop runs in its own
thread, reconnects automatically with exponential back-off and queues QoS 1/2 messages
while disconnected.

Optionally, a retained *state topic* per identity (default
``recognar/{camera_id}/identities/{gid}``) always holds the latest observation and a
``visible`` flag, so a client that subscribes late immediately gets the current state.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from typing import Any

from recognar.core.events import event_to_dict, observation_to_dict
from recognar.core.types import EventType, IdentityEvent

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "recognar/{camera_id}/{type}"
DEFAULT_STATE_TOPIC = "recognar/{camera_id}/identities/{gid}"

# Events after which an identity is visible / not visible.
_VISIBLE_TYPES = {
    EventType.NEW_IDENTITY,
    EventType.UPDATED,
    EventType.REAPPEARED,
    EventType.ENROLLED_MATCH,
    EventType.UNKNOWN_PRESENT,
}


def _topic_fields(event: IdentityEvent) -> dict[str, str]:
    obs = event.observation
    return {
        "camera_id": obs.camera_id,
        "type": event.type.value,
        "gid": obs.gid,
        "cls": obs.cls,
        "domain": obs.domain.value,
        "mobility": obs.mobility.value,
    }


def format_topic(template: str, event: IdentityEvent) -> str:
    """Fill ``template`` with ``camera_id``, ``type``, ``gid``, ``cls``, ``domain`` and
    ``mobility``. MQTT wildcard characters (``+`` and ``#``) are replaced by ``_``."""
    fields = {
        k: v.replace("+", "_").replace("#", "_").replace("/", "_")
        for k, v in _topic_fields(event).items()
    }
    try:
        return template.format(**fields)
    except KeyError as exc:
        raise ValueError(f"unknown field {exc} in MQTT topic template {template!r}") from None


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"))


def _create_client(client_id: str | None, transport: str) -> Any:
    try:
        import paho.mqtt.client as paho  # noqa: PLC0415  (optional dependency)
        from paho.mqtt.enums import CallbackAPIVersion  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "the 'mqtt' output sink needs paho-mqtt>=2: pip install 'recognar[mqtt]'"
        ) from exc
    if transport not in ("tcp", "websockets"):
        raise ValueError(f"transport must be 'tcp' or 'websockets', got {transport!r}")
    return paho.Client(
        CallbackAPIVersion.VERSION2,
        client_id=client_id or "",
        transport="websockets" if transport == "websockets" else "tcp",
    )


class MqttSink:
    """Publishes identity events to an MQTT broker.

    Args:
        host, port, keepalive: broker address.
        topic: event topic template (see ``format_topic``).
        qos: MQTT QoS (0, 1 or 2) for every message.
        retain: retain event messages. ``True`` retains all, a list of event type names
            retains only those (e.g. ``["lost"]``), ``False`` none.
        state_topic: retained per-identity "current state" topic template, or ``None``
            to disable. Payload: ``{"visible": bool, "timestamp": t, "last_event": type,
            "observation": {...}}``.
        client_id, username: MQTT credentials (the password is read from the environment
            variable named by ``password_env`` so it never lives in a config file).
        tls: enable TLS with the system CA bundle.
        transport: ``"tcp"`` or ``"websockets"``.
        reconnect_min_s, reconnect_max_s: reconnect back-off bounds.
        client: an already-built paho-compatible client (tests, custom setups). It is
            connected with ``connect_async`` + ``loop_start`` unless ``connect`` is False.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 1883,
        topic: str = DEFAULT_TOPIC,
        qos: int = 0,
        retain: bool | Sequence[str] = False,
        state_topic: str | None = DEFAULT_STATE_TOPIC,
        client_id: str | None = None,
        username: str | None = None,
        password_env: str | None = None,
        tls: bool = False,
        transport: str = "tcp",
        keepalive: int = 60,
        reconnect_min_s: int = 1,
        reconnect_max_s: int = 30,
        client: Any | None = None,
        connect: bool = True,
    ) -> None:
        if qos not in (0, 1, 2):
            raise ValueError(f"qos must be 0, 1 or 2, got {qos}")
        self.topic = topic
        self.state_topic = state_topic
        self.qos = qos
        if isinstance(retain, bool):
            self._retain_types: set[EventType] = set(EventType) if retain else set()
        else:
            self._retain_types = {EventType(t) for t in retain}
        self.failed = 0
        """Publish calls rejected by the client (e.g. disconnected with QoS 0)."""

        self._client = client if client is not None else _create_client(client_id, transport)
        self._closed = False
        if client is None:
            if username is not None:
                password = os.environ.get(password_env) if password_env else None
                self._client.username_pw_set(username, password)
            if tls:
                self._client.tls_set()
            self._client.reconnect_delay_set(reconnect_min_s, reconnect_max_s)
            self._client.on_connect = self._on_connect
            self._client.on_disconnect = self._on_disconnect
        if connect:
            self._client.connect_async(host, port, keepalive)
            self._client.loop_start()

    @property
    def client(self) -> Any:
        return self._client

    @staticmethod
    def _on_connect(client: Any, userdata: Any, flags: Any, reason: Any, props: Any) -> None:
        log.info("MQTT connected: %s", reason)

    @staticmethod
    def _on_disconnect(client: Any, userdata: Any, flags: Any, reason: Any, props: Any) -> None:
        log.warning("MQTT disconnected (%s); paho will reconnect", reason)

    def _send(self, topic: str, payload: str, retain: bool) -> None:
        try:
            info = self._client.publish(topic, payload, qos=self.qos, retain=retain)
        except Exception:
            self.failed += 1
            log.exception("MQTT publish to %s failed", topic)
            return
        rc = getattr(info, "rc", 0)
        if rc not in (0, None):
            self.failed += 1
            log.debug("MQTT publish to %s returned rc=%s", topic, rc)

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        if self._closed:
            return
        for ev in events:
            self._send(
                format_topic(self.topic, ev),
                _dumps(event_to_dict(ev)),
                ev.type in self._retain_types,
            )
            if self.state_topic is not None and ev.type is not EventType.STATE_CHANGED:
                state = {
                    "visible": ev.type in _VISIBLE_TYPES,
                    "timestamp": ev.timestamp,
                    "last_event": ev.type.value,
                    "observation": observation_to_dict(ev.observation),
                }
                self._send(format_topic(self.state_topic, ev), _dumps(state), True)

    def clear_state(self, event: IdentityEvent) -> None:
        """Delete the retained state message of ``event``'s identity (e.g. on erasure)."""
        if self.state_topic is not None:
            self._send(format_topic(self.state_topic, event), "", True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._client.disconnect()
            self._client.loop_stop()
        except Exception:
            log.exception("error while closing MQTT client")
