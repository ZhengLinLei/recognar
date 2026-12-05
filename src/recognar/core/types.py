"""Core data contracts shared by every Recognar module.

These types are the boundary between work packages. Changing a field here is a
breaking change for every module: only the integrator edits this file (see CLAUDE.md).

Conventions:
    * Images are BGR ``uint8`` arrays of shape ``(H, W, 3)`` (OpenCV / Ultralytics order).
    * Bounding boxes are ``float`` arrays ``[x1, y1, x2, y2]`` in pixel coordinates.
    * Timestamps are seconds (``float``) on the robot's clock, not wall-clock time.
    * Distances are metres; poses are 4x4 homogeneous transforms ``T_world_cam``
      that map points from the camera frame into the world (map) frame.
    * Embedding vectors are 1-D ``float32`` and L2-normalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]
ImageArray = npt.NDArray[np.uint8]

_NORM_TOLERANCE = 1e-3


class Mobility(StrEnum):
    """How an object class behaves in the world. Declared per class by the client."""

    STATIC = "static"
    """Never moves (traffic light, door, rack). Identity comes from world position."""

    SEMI_STATIC = "semi_static"
    """Fixed location but with a lifecycle (fire, parked car). Position + state."""

    DYNAMIC = "dynamic"
    """Moves around (person, pet). Identity comes from appearance re-identification."""


class Domain(StrEnum):
    """Which re-identification family handles a class."""

    PERSON = "person"
    PET = "pet"
    OBJECT = "object"


class Modality(StrEnum):
    """Kind of appearance evidence an embedding represents."""

    FACE = "face"
    BODY = "body"
    PET_BODY = "pet_body"
    PET_FACE = "pet_face"
    GENERIC = "generic"


class EventType(StrEnum):
    NEW_IDENTITY = "new_identity"
    """First time this identity has ever been observed."""

    REAPPEARED = "reappeared"
    """A known identity seen again after being absent longer than ``reappear_after_s``."""

    UPDATED = "updated"
    """Routine per-frame observation of an identity that is currently visible."""

    LOST = "lost"
    """An identity stopped being visible for longer than ``lost_after_s``."""

    ENROLLED_MATCH = "enrolled_match"
    """An observation matched an identity the client enrolled (named / authorised)."""

    UNKNOWN_PRESENT = "unknown_present"
    """A dynamic identity that is not enrolled is visible."""

    STATE_CHANGED = "state_changed"
    """A semi-static landmark changed lifecycle state (e.g. fire ACTIVE -> GONE)."""


class LandmarkState(StrEnum):
    ACTIVE = "active"
    """Observed recently."""

    NOT_SEEN = "not_seen"
    """The location was in view recently but the object was not detected."""

    GONE = "gone"
    """Not seen for longer than the configured lifecycle timeout."""


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole intrinsics of the camera that produced a frame (rectified image)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image size must be positive")

    @property
    def matrix(self) -> FloatArray:
        """The 3x3 camera matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class Frame:
    """One image from one camera, optionally with aligned depth."""

    image: ImageArray
    timestamp: float
    camera_id: str = "cam0"
    intrinsics: CameraIntrinsics | None = None
    depth: FloatArray | None = None
    """Depth in metres aligned with ``image`` (``H x W``); NaN or 0 where unknown."""

    def __post_init__(self) -> None:
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(f"image must be HxWx3, got shape {self.image.shape}")
        if self.depth is not None and self.depth.shape != self.image.shape[:2]:
            raise ValueError(
                f"depth shape {self.depth.shape} does not match image {self.image.shape[:2]}"
            )

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(frozen=True, slots=True)
class Pose:
    """Pose of the *camera* in a world frame at a given time.

    Produced by a ``PoseSource`` from wheel odometry, rtabmap, GPS, etc.
    """

    timestamp: float
    T_world_cam: FloatArray
    """4x4 homogeneous transform: ``p_world = T_world_cam @ p_cam``."""

    frame_id: str = "map"
    covariance: FloatArray | None = None
    """6x6 covariance over (x, y, z, roll, pitch, yaw), if the source provides one."""

    anchor: str | None = None
    """Id of the pose-graph node (e.g. rtabmap node id) this pose is attached to, so
    landmarks can be re-optimised after a loop closure."""

    def __post_init__(self) -> None:
        if self.T_world_cam.shape != (4, 4):
            raise ValueError(f"T_world_cam must be 4x4, got {self.T_world_cam.shape}")
        if self.covariance is not None and self.covariance.shape != (6, 6):
            raise ValueError(f"covariance must be 6x6, got {self.covariance.shape}")

    @property
    def translation(self) -> FloatArray:
        return self.T_world_cam[:3, 3]

    @property
    def rotation(self) -> FloatArray:
        return self.T_world_cam[:3, :3]


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output, already associated by the short-term tracker."""

    bbox_xyxy: FloatArray
    cls: str
    score: float
    track_id: int | None = None
    """Short-term id from the tracker; only valid within one continuous sequence."""

    mask: npt.NDArray[np.bool_] | None = None
    """Instance mask, ``(H, W)`` boolean at frame resolution (consumers may also accept
    any resolution that resizes to the frame)."""

    keypoints: FloatArray | None = None
    """``(K, 3)`` array of (x, y, visibility) if the model is a pose model."""

    def __post_init__(self) -> None:
        if self.bbox_xyxy.shape != (4,):
            raise ValueError(f"bbox_xyxy must have shape (4,), got {self.bbox_xyxy.shape}")
        x1, y1, x2, y2 = (float(v) for v in self.bbox_xyxy)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"invalid bbox {self.bbox_xyxy.tolist()}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")

    @property
    def center(self) -> FloatArray:
        x1, y1, x2, y2 = self.bbox_xyxy
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float64)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return float((x2 - x1) * (y2 - y1))


@dataclass(frozen=True, slots=True)
class Embedding:
    """An appearance descriptor for one detection."""

    vector: npt.NDArray[np.float32]
    model: str
    """Model identifier including version, e.g. ``"arcface_r100@1"``. Embeddings from
    different models are never compared."""

    modality: Modality
    quality: float = 1.0
    """0..1 estimate of how trustworthy this sample is (blur, size, occlusion, pose)."""

    def __post_init__(self) -> None:
        if self.vector.ndim != 1 or self.vector.size == 0:
            raise ValueError("embedding vector must be a non-empty 1-D array")
        norm = float(np.linalg.norm(self.vector))
        if abs(norm - 1.0) > _NORM_TOLERANCE:
            raise ValueError(f"embedding must be L2-normalised (norm={norm:.4f})")
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError(f"quality must be in [0, 1], got {self.quality}")

    @classmethod
    def from_raw(
        cls,
        raw: npt.ArrayLike,
        model: str,
        modality: Modality,
        quality: float = 1.0,
    ) -> Embedding:
        """Build an embedding from an unnormalised model output."""
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError("cannot normalise a zero or non-finite vector")
        return cls(vector=vec / norm, model=model, modality=modality, quality=quality)

    def similarity(self, other: Embedding) -> float:
        """Cosine similarity in [-1, 1]. Raises if the embeddings are not comparable."""
        if self.model != other.model:
            raise ValueError(f"cannot compare embeddings from {self.model} and {other.model}")
        return float(np.dot(self.vector, other.vector))


@dataclass(frozen=True, slots=True)
class IdentityObservation:
    """Main output: one detection resolved to a persistent global identity."""

    gid: str
    cls: str
    domain: Domain
    mobility: Mobility
    bbox_xyxy: FloatArray
    confidence: float
    """Confidence in the *identity assignment* (not the detector score)."""

    timestamp: float
    first_seen: float
    last_seen: float
    camera_id: str = "cam0"
    track_id: int | None = None
    label: str | None = None
    """Name given by the client at enrolment ("Jack", "operator_1")."""

    is_new: bool = False
    is_enrolled: bool = False
    world_position: FloatArray | None = None
    """xyz in the pose frame, when a pose source is available."""

    state: LandmarkState | None = None
    """Lifecycle state, only for static / semi-static identities."""

    evidence: dict[str, float] = field(default_factory=dict)
    """Per-cue scores that led to the decision, e.g. ``{"face": 0.71, "spatial": 0.9}``."""

    def __post_init__(self) -> None:
        if not self.gid:
            raise ValueError("gid must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.first_seen > self.last_seen:
            raise ValueError("first_seen must be <= last_seen")


@dataclass(frozen=True, slots=True)
class IdentityEvent:
    type: EventType
    observation: IdentityObservation
    timestamp: float


@dataclass(frozen=True, slots=True)
class ResolverResult:
    """What an ``IdentityResolver`` returns for one frame."""

    observations: list[IdentityObservation] = field(default_factory=list)
    """One per detection that was resolved to an identity (visible this frame)."""

    events: list[IdentityEvent] = field(default_factory=list)
    """Events only the resolver can know about, e.g. ``STATE_CHANGED`` of a landmark that
    is *not* visible. Visibility events (new, updated, lost...) are derived by the
    pipeline from ``observations`` and must not be emitted here."""


# --- Records returned by stores -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdentityRecord:
    """A persisted dynamic identity in the gallery."""

    gid: str
    domain: Domain
    created_at: float
    last_seen: float
    label: str | None = None
    enrolled: bool = False
    num_prototypes: int = 0
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GalleryMatch:
    gid: str
    score: float
    """Cosine similarity of the best prototype of ``gid`` against the query."""

    modality: Modality


@dataclass(frozen=True, slots=True)
class Landmark:
    """A persisted static / semi-static identity in the landmark map."""

    gid: str
    cls: str
    position: FloatArray
    """xyz in ``frame_id``."""

    frame_id: str
    first_seen: float
    last_seen: float
    num_observations: int
    state: LandmarkState = LandmarkState.ACTIVE
    covariance: FloatArray | None = None
    """3x3 position covariance."""

    anchor: str | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class LandmarkMatch:
    gid: str
    distance: float
    """Metric (or Mahalanobis, if covariances are known) distance to the landmark."""

    score: float
    """0..1, 1 = exact position match."""
