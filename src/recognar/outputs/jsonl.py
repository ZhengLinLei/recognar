"""JSON Lines sink: one event per line. The simplest output, used for debugging and replay."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from recognar.core.events import event_to_dict
from recognar.core.types import IdentityEvent


class JsonlSink:
    """Writes events to ``path`` (parent directories are created) or to stdout if ``"-"``."""

    def __init__(self, path: str | Path = "-", append: bool = False) -> None:
        self.path = str(path)
        self._owns_stream = self.path != "-"
        if self._owns_stream:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._stream: TextIO = target.open("a" if append else "w", encoding="utf-8")
        else:
            self._stream = sys.stdout

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        for ev in events:
            self._stream.write(json.dumps(event_to_dict(ev), separators=(",", ":")))
            self._stream.write("\n")
        self._stream.flush()

    def close(self) -> None:
        if self._owns_stream and not self._stream.closed:
            self._stream.close()
