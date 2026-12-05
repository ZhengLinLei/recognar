"""Interfaces between Recognar modules.

Every work package implements one or more of these protocols and is tested against
mocks of the others. Only the integrator edits this file (see CLAUDE.md).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

from recognar.core.types import (
    CameraIntrinsics,
    Detection,
    Domain,
    Embedding,
    FloatArray,
    Frame,
    GalleryMatch,
    IdentityEvent,
    IdentityRecord,
    Landmark,
    LandmarkMatch,
    LandmarkState,
    Modality,
    Pose,
    ResolverResult,
)


@runtime_checkable
class FrameSource(Protocol):
    """Produces frames in timestamp order (video file, camera, rosbag, ROS topic)."""

    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


@runtime_checkable
class PoseSource(Protocol):
    """Provides the camera pose in a world frame (odometry, rtabmap, GPS)."""

    @property
    def frame_id(self) -> str: ...

    def pose_at(self, timestamp: float) -> Pose | None:
        """Pose at ``timestamp`` (interpolated if needed), or None if unknown."""
        ...


@runtime_checkable
class Detector(Protocol):
    """Object detector plus short-term tracker (e.g. YOLO + ByteTrack)."""

    @property
    def class_names(self) -> Sequence[str]: ...

    def detect(self, frame: Frame) -> list[Detection]:
        """Detections for ``frame`` with ``track_id`` filled in when tracking is enabled."""
        ...

    def reset(self) -> None:
        """Drop short-term tracker state (e.g. on a new sequence)."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Extracts appearance embeddings for detections of the classes it supports."""

    @property
    def modality(self) -> Modality: ...

    @property
    def model_name(self) -> str:
        """Model identifier with version, copied into every ``Embedding.model``."""
        ...

    def supports(self, cls: str) -> bool: ...

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        """One entry per input detection; None when no usable embedding could be
        extracted (e.g. no visible face, crop too small)."""
        ...


@runtime_checkable
class Gallery(Protocol):
    """Persistent store of dynamic identities and their appearance prototypes."""

    def create_identity(
        self,
        domain: Domain,
        timestamp: float,
        label: str | None = None,
        enrolled: bool = False,
    ) -> str:
        """Create a new identity and return its gid."""
        ...

    def add(self, gid: str, embedding: Embedding, timestamp: float) -> None:
        """Add an appearance sample. The store decides whether it becomes a prototype."""
        ...

    def query(
        self,
        embedding: Embedding,
        k: int = 5,
        domain: Domain | None = None,
    ) -> list[GalleryMatch]:
        """Top-k identities by best-prototype cosine similarity, highest first.
        Only prototypes produced by the same ``embedding.model`` are compared."""
        ...

    def get(self, gid: str) -> IdentityRecord | None: ...

    def list(self, domain: Domain | None = None) -> list[IdentityRecord]: ...

    def update(
        self,
        gid: str,
        *,
        label: str | None = None,
        enrolled: bool | None = None,
        last_seen: float | None = None,
    ) -> None: ...

    def merge(self, keep_gid: str, drop_gid: str) -> None:
        """Fold ``drop_gid`` into ``keep_gid`` (both turned out to be the same entity)."""
        ...

    def delete(self, gid: str) -> None:
        """Remove the identity and every sample derived from it (right to erasure)."""
        ...


@runtime_checkable
class LandmarkMap(Protocol):
    """Persistent map of static / semi-static identities anchored in world coordinates."""

    @property
    def frame_id(self) -> str: ...

    def associate(
        self,
        cls: str,
        position: FloatArray,
        covariance: FloatArray | None = None,
    ) -> LandmarkMatch | None:
        """Best existing landmark of class ``cls`` within that class's radius, or None."""
        ...

    def upsert(
        self,
        cls: str,
        position: FloatArray,
        timestamp: float,
        gid: str | None = None,
        covariance: FloatArray | None = None,
        anchor: str | None = None,
        *,
        anchor_pose: Pose | FloatArray | None = None,
    ) -> str:
        """Fuse an observation into landmark ``gid`` or create a new one; returns gid.

        ``anchor_pose`` is the current pose (``T_world_anchor``) of pose-graph node
        ``anchor``; it lets ``reanchor`` move the landmark after a loop closure."""
        ...

    def get(self, gid: str) -> Landmark | None: ...

    def in_view(
        self,
        pose: Pose,
        max_range_m: float,
        *,
        intrinsics: CameraIntrinsics | None = None,
    ) -> list[Landmark]:
        """Landmarks that should be visible from ``pose`` (used for NOT_SEEN detection);
        with ``intrinsics``, restricted to the camera's field of view."""
        ...

    def set_state(self, gid: str, state: LandmarkState, timestamp: float) -> None: ...

    def reanchor(self, anchor_poses: dict[str, Pose]) -> None:
        """Move landmarks after the pose graph was re-optimised (e.g. loop closure)."""
        ...

    def delete(self, gid: str) -> None: ...


@runtime_checkable
class IdentityResolver(Protocol):
    """Turns tracked detections into persistent identities (the core of Recognar).

    The pipeline only passes detections whose class has a ``ClassPolicy``.
    """

    def resolve(
        self,
        frame: Frame,
        pose: Pose | None,
        detections: Sequence[Detection],
    ) -> ResolverResult: ...

    def reset(self) -> None:
        """Forget short-term (per-track) state. Persistent stores are untouched."""
        ...


@runtime_checkable
class OutputSink(Protocol):
    """Delivers identity events to the client (Python callback, ROS 2, MQTT, ...)."""

    def publish(self, events: Sequence[IdentityEvent]) -> None: ...

    def close(self) -> None: ...
