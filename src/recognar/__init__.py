"""Recognar: persistent identities on top of YOLO detections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"
__all__ = ["Recognar", "__version__"]

if TYPE_CHECKING:
    from recognar.api import Recognar


def __getattr__(name: str) -> Any:
    # Lazy: ``import recognar`` stays light (no pipeline, numpy-heavy modules or models).
    if name == "Recognar":
        from recognar.api import Recognar  # noqa: PLC0415

        return Recognar
    raise AttributeError(f"module 'recognar' has no attribute {name!r}")
