"""Builds output sinks from configuration.

Sink modules register a factory with ``register_sink``; WP-F adds ``python``, ``mqtt``,
``websocket`` and ``ros2``. Each configured sink is wrapped in an event-type filter when
its ``emit`` list is non-empty.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from recognar.core.config import SinkConfig
from recognar.core.interfaces import OutputSink
from recognar.core.types import EventType, IdentityEvent
from recognar.outputs.jsonl import JsonlSink

SinkFactory = Callable[..., OutputSink]

_FACTORIES: dict[str, SinkFactory] = {}


def register_sink(name: str, factory: SinkFactory) -> None:
    _FACTORIES[name] = factory


def available_sinks() -> list[str]:
    return sorted(_FACTORIES)


class FilteredSink:
    """Forwards only the configured event types to the wrapped sink."""

    def __init__(self, inner: OutputSink, types: set[EventType]) -> None:
        self.inner = inner
        self.types = types

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        selected = [e for e in events if e.type in self.types]
        if selected:
            self.inner.publish(selected)

    def close(self) -> None:
        self.inner.close()


def build_sink(cfg: SinkConfig) -> OutputSink:
    try:
        factory = _FACTORIES[cfg.type]
    except KeyError:
        raise ValueError(
            f"unknown output sink {cfg.type!r}; available: {available_sinks()}"
        ) from None
    options: dict[str, Any] = dict(cfg.options)
    sink = factory(**options)
    if cfg.emit:
        try:
            types = {EventType(t) for t in cfg.emit}
        except ValueError as exc:
            raise ValueError(f"sink {cfg.type!r}: {exc}") from None
        return FilteredSink(sink, types)
    return sink


def build_sinks(configs: Sequence[SinkConfig]) -> list[OutputSink]:
    return [build_sink(c) for c in configs]


register_sink("jsonl", JsonlSink)
