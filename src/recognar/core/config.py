"""Configuration schema (YAML -> validated Pydantic models).

One YAML file per deployment scenario. Each work package reads only its own section;
adding a field to a section is fine, renaming or removing one needs the integrator.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from recognar.core.types import Domain, Mobility, Modality

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
PositiveInt = Annotated[int, Field(gt=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DepthSource(StrEnum):
    SENSOR = "sensor"
    """Aligned depth image (RGB-D or stereo)."""

    TRIANGULATION = "triangulation"
    """Triangulate a track from several views with known poses."""

    GROUND_PLANE = "ground_plane"
    """Assume the bottom of the bbox touches a flat ground plane."""


class LifecycleConfig(_Strict):
    """Semi-static landmark lifecycle timings."""

    not_seen_after_s: PositiveFloat = 10.0
    """In view but undetected for this long -> NOT_SEEN."""

    gone_after_s: PositiveFloat = 300.0
    """NOT_SEEN for this long -> GONE."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.gone_after_s < self.not_seen_after_s:
            raise ValueError("gone_after_s must be >= not_seen_after_s")
        return self


class ClassPolicy(_Strict):
    """How one detector class is turned into identities."""

    mobility: Mobility
    domain: Domain = Domain.OBJECT
    radius_m: PositiveFloat = 1.0
    """Static / semi-static: same class within this radius is the same landmark."""

    min_observations: PositiveInt = 3
    """Consistent observations required before a new identity is created."""

    modalities: tuple[Modality, ...] = ()
    """Dynamic: embedders to run. Empty = domain default."""

    lifecycle: LifecycleConfig | None = None
    """Semi-static only."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.lifecycle is not None and self.mobility is not Mobility.SEMI_STATIC:
            raise ValueError("lifecycle is only valid for semi_static classes")
        if self.modalities and self.mobility is not Mobility.DYNAMIC:
            raise ValueError("modalities are only valid for dynamic classes")
        return self

    def effective_modalities(self) -> tuple[Modality, ...]:
        if self.modalities:
            return self.modalities
        return DEFAULT_MODALITIES[self.domain]

    def effective_lifecycle(self) -> LifecycleConfig | None:
        if self.mobility is Mobility.SEMI_STATIC:
            return self.lifecycle or LifecycleConfig()
        return None


DEFAULT_MODALITIES: dict[Domain, tuple[Modality, ...]] = {
    Domain.PERSON: (Modality.FACE, Modality.BODY),
    Domain.PET: (Modality.PET_BODY, Modality.PET_FACE),
    Domain.OBJECT: (Modality.GENERIC,),
}


class DetectorConfig(_Strict):
    model: str = "weights/yolo11n.pt"
    """Local model file (.pt / .onnx / .engine). Never downloaded at run time: a missing
    file is an error; fetch the standard one with ``recognar weights download yolo11n``."""
    confidence: Probability = 0.25
    iou: Probability = 0.7
    tracker: str = "bytetrack.yaml"
    device: str | None = None
    """``"cpu"``, ``"cuda:0"``, ``"mps"``; None = auto."""

    image_size: PositiveInt = 640


class ScoreCalibration(_Strict):
    """Where one embedding model's raw cosine scores sit on the resolver's decision scale.

    Models score on different scales (SFace impostors stay below ~0.4, DINOv2 impostors
    reach ~0.8), so raw cosines are mapped piecewise-linearly before fusion: raw
    ``reject`` -> ``ResolverConfig.reject_threshold``, raw ``accept`` ->
    ``accept_threshold``, 0 -> 0 and 1 -> 1. Calibrate both values on labelled pairs with
    ``eval.metrics.reid.select_resolver_thresholds``.
    """

    accept: Probability
    """Raw cosine treated as "same identity" (e.g. the score at the target FAR)."""

    reject: Probability
    """Raw cosine treated as "clearly someone else" (e.g. the score at the target FRR)."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not 0.0 < self.reject < self.accept < 1.0:
            raise ValueError("calibration needs 0 < reject < accept < 1")
        return self


class ResolverConfig(_Strict):
    accept_threshold: Probability = 0.6
    """Fused score at or above which a track is assigned an existing identity."""

    reject_threshold: Probability = 0.4
    """Fused score below which a track is considered a new identity."""

    confirm_frames: PositiveInt = 3
    """Frames of consistent evidence before confirming a new/matched identity."""

    reverify_every_n_frames: PositiveInt = 30
    lost_after_s: PositiveFloat = 2.0
    reappear_after_s: PositiveFloat = 30.0
    modality_weights: dict[Modality, PositiveFloat] = Field(
        default_factory=lambda: {
            Modality.FACE: 1.0,
            Modality.BODY: 0.5,
            Modality.PET_BODY: 1.0,
            Modality.PET_FACE: 0.8,
            Modality.GENERIC: 1.0,
        }
    )
    body_half_life_s: PositiveFloat = 8 * 3600.0
    """Clothing / body evidence weight halves every this many seconds since it was stored."""

    persistent: bool = True
    """Use the persistent resolver (gallery + landmark map). False = plain tracker ids."""

    decide_on_loss: bool = True
    """A track that leaves while still undecided (seen for at least ``confirm_frames``) is
    decided once it has been gone ``lost_after_s``: matched if its evidence already passes
    ``accept_threshold``, otherwise a new identity, reported with its last detection. Without
    this, someone walking past in less than ``max_pending_frames`` frames is never reported."""

    max_pending_frames: PositiveInt = 15
    """An undecided track (score between the thresholds, or no usable embedding) becomes a
    new identity after this many frames."""

    reverify_failures: PositiveInt = 2
    """Consecutive failed re-verifications (own gid scoring below ``reject_threshold``)
    after which a confirmed track is re-identified from scratch (tracker id switch)."""

    track_ttl_s: PositiveFloat = 5.0
    """Short-term state of a track not seen for this long is dropped."""

    query_k: PositiveInt = 5
    """Candidates retrieved from the gallery per embedding."""

    max_overlap: Probability = 0.3
    """Appearance of a detection is ignored (no vote, no gallery sample) in frames where
    more than this fraction of its box is covered by another detection: its crop shows
    someone else too."""

    max_embeddings_per_frame: PositiveInt | None = None
    """Latency budget: at most this many tracks are embedded per frame (undecided tracks
    with the least evidence first, then the most overdue re-verifications); the rest wait
    for a later frame. None = no limit."""

    score_calibration: dict[str, ScoreCalibration] = Field(default_factory=dict)
    """Per-model calibration, keyed by embedding ``model_name`` or a prefix of it (e.g.
    ``face_recognition_sface``). Models without one are used raw. ``embedders[].calibration``
    is the usual place to set it; this map is for embedders passed in code."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.reject_threshold > self.accept_threshold:
            raise ValueError("reject_threshold must be <= accept_threshold")
        return self


class GalleryConfig(_Strict):
    path: Path = Path("data/recognar.db")
    max_prototypes_per_identity: PositiveInt = 32
    min_quality: Probability = 0.5
    encrypt: bool = False
    key_env: str = "RECOGNAR_KEY"
    """Environment variable holding the encryption key (never stored in config)."""

    retention_days: PositiveInt | None = None
    """Delete non-enrolled identities not seen for this many days. None = keep forever."""

    store_images: bool = False
    """Store thumbnail crops. Off by default: embeddings only (privacy)."""


class GeoOrigin(_Strict):
    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]
    altitude: float = 0.0


class SpatialConfig(_Strict):
    frame_id: str = "map"
    depth_sources: tuple[DepthSource, ...] = (
        DepthSource.SENSOR,
        DepthSource.TRIANGULATION,
        DepthSource.GROUND_PLANE,
    )
    """Tried in order until one yields a position."""

    max_range_m: PositiveFloat = 30.0
    camera_height_m: PositiveFloat | None = None
    """Needed for GROUND_PLANE."""

    geo_origin: GeoOrigin | None = None
    """Origin of the local ENU frame when poses come from GPS."""

    map_path: Path = Path("data/landmarks.db")


class IntrinsicsConfig(_Strict):
    """Pinhole intrinsics of the (rectified) camera image, in pixels."""

    fx: PositiveFloat
    fy: PositiveFloat
    cx: float
    cy: float
    width: PositiveInt
    height: PositiveInt


class CameraMountConfig(_Strict):
    """Where the camera sits on the robot body whose pose the pose source gives (ROS body
    convention: x forward, y left, z up)."""

    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Camera position in the body frame (m)."""

    rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Roll, pitch, yaw of the camera link in the body frame (degrees; pitch > 0 = tilted
    down, e.g. 90 for a nadir drone camera)."""


class CameraConfig(_Strict):
    intrinsics: IntrinsicsConfig | None = None
    """Needed by static / semi-static classes (projection to the world)."""

    mount: CameraMountConfig | None = None
    """Body -> camera extrinsic. None = the pose source already gives the camera pose
    (OpenCV optical frame)."""


class EmbedderConfig(_Strict):
    """One appearance embedder. Built by ``recognar.resolver.builder.build_embedders``."""

    kind: str
    """Built-in kind (``generic_hist``, ``face_onnx``, ``body_onnx``, ``pet_onnx``,
    ``pet_timm``) or ``"package.module:callable"`` taking ``**options``."""

    options: dict[str, Any] = Field(default_factory=dict)

    calibration: ScoreCalibration | None = None
    """Raw-score anchors of this embedder's model (see ``ScoreCalibration``)."""


class SinkConfig(_Strict):
    type: str
    """``"jsonl"``, ``"python"``, ``"mqtt"``, ``"websocket"``, ``"ros2"``."""

    options: dict[str, Any] = Field(default_factory=dict)
    emit: tuple[str, ...] = ()
    """Event types to forward. Empty = all."""


class RecognarConfig(_Strict):
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    resolver: ResolverConfig = Field(default_factory=ResolverConfig)
    gallery: GalleryConfig = Field(default_factory=GalleryConfig)
    spatial: SpatialConfig = Field(default_factory=SpatialConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    classes: dict[str, ClassPolicy] = Field(default_factory=dict)
    """Policy per detector class name. Classes not listed use ``default_policy``."""

    default_policy: ClassPolicy | None = None
    """None = classes not listed in ``classes`` are ignored."""

    embedders: tuple[EmbedderConfig, ...] = ()
    """Appearance embedders for dynamic classes. Empty = dynamic identities cannot be
    re-identified (each track becomes a new identity)."""

    outputs: tuple[SinkConfig, ...] = (SinkConfig(type="jsonl"),)

    def policy_for(self, cls: str) -> ClassPolicy | None:
        return self.classes.get(cls, self.default_policy)

    @property
    def needs_pose(self) -> bool:
        policies = [*self.classes.values()]
        if self.default_policy is not None:
            policies.append(self.default_policy)
        return any(p.mobility is not Mobility.DYNAMIC for p in policies)


def load_config(path: str | Path) -> RecognarConfig:
    """Load and validate a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return RecognarConfig.model_validate(raw)
