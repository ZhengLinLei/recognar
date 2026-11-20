"""Core contracts: types, interfaces, configuration and id generation."""

from recognar.core.config import ClassPolicy, RecognarConfig, load_config
from recognar.core.types import (
    CameraIntrinsics,
    Detection,
    Domain,
    Embedding,
    EventType,
    Frame,
    GalleryMatch,
    IdentityEvent,
    IdentityObservation,
    IdentityRecord,
    Landmark,
    LandmarkMatch,
    LandmarkState,
    Mobility,
    Modality,
    Pose,
)

__all__ = [
    "CameraIntrinsics",
    "ClassPolicy",
    "Detection",
    "Domain",
    "Embedding",
    "EventType",
    "Frame",
    "GalleryMatch",
    "IdentityEvent",
    "IdentityObservation",
    "IdentityRecord",
    "Landmark",
    "LandmarkMatch",
    "LandmarkState",
    "Mobility",
    "Modality",
    "Pose",
    "RecognarConfig",
    "load_config",
]
