"""One-call façade: projection + association + lifecycle for one frame.

The identity resolver (E3) can use ``SpatialEngine.process`` for every static /
semi-static detection and turn the result into ``IdentityObservation``s and
``STATE_CHANGED`` events (see ``lifecycle.transition_event``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from recognar.core.config import ClassPolicy, SpatialConfig
from recognar.core.interfaces import LandmarkMap
from recognar.core.types import Detection, FloatArray, Frame, Pose
from recognar.spatial.associator import AssociatorSettings, SpatialAssignment, SpatialAssociator
from recognar.spatial.geometry import ProjectedPoint, ProjectionSettings, SpatialProjector
from recognar.spatial.lifecycle import LandmarkLifecycle, LifecycleSettings, StateTransition


@dataclass(frozen=True, slots=True)
class SpatialFrameResult:
    points: list[ProjectedPoint | None] = field(default_factory=list)
    """World projection per input detection (None: class not spatial or no method worked)."""

    assignments: list[SpatialAssignment | None] = field(default_factory=list)
    """Landmark assignment per input detection."""

    transitions: list[StateTransition] = field(default_factory=list)


class SpatialEngine:
    def __init__(
        self,
        landmark_map: LandmarkMap,
        policies: Mapping[str, ClassPolicy],
        config: SpatialConfig | None = None,
        *,
        default_policy: ClassPolicy | None = None,
        projection: ProjectionSettings | None = None,
        association: AssociatorSettings | None = None,
        lifecycle: LifecycleSettings | None = None,
    ) -> None:
        self.config = config or SpatialConfig()
        self.map = landmark_map
        self.projector = SpatialProjector(self.config, projection)
        self.associator = SpatialAssociator(
            landmark_map, policies, association, default_policy=default_policy
        )
        self.lifecycle = LandmarkLifecycle(
            landmark_map,
            policies,
            lifecycle or LifecycleSettings(detect_range_m=self.config.max_range_m),
            default_policy=default_policy,
        )

    def process(
        self,
        frame: Frame,
        pose: Pose | None,
        detections: Sequence[Detection],
        anchor_pose: Pose | FloatArray | None = None,
    ) -> SpatialFrameResult:
        if pose is None:
            transitions = self.lifecycle.update(None, frame.timestamp, ())
            return SpatialFrameResult(
                [None] * len(detections), [None] * len(detections), transitions
            )
        spatial = [self.associator.policy(d.cls) is not None for d in detections]
        points: list[ProjectedPoint | None] = [
            self.projector.project(frame, pose, d) if ok else None
            for d, ok in zip(detections, spatial, strict=True)
        ]
        self.projector.bank.prune(frame.timestamp)
        assignments = self.associator.update(detections, points, frame.timestamp, pose, anchor_pose)
        detected = [a.gid for a in assignments if a is not None and a.gid is not None]
        transitions = self.lifecycle.update(pose, frame.timestamp, detected, frame.intrinsics)
        return SpatialFrameResult(points, assignments, transitions)

    def reset(self) -> None:
        """Forget short-term state (tracks, candidates); the map is untouched."""
        self.projector.reset()
        self.associator.reset()
        self.lifecycle.reset()
