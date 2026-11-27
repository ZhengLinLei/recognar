"""Stage-E1 resolver: the identity is just the short-term tracker id.

This reproduces what plain YOLO tracking gives (ids valid only within one continuous
sequence) and exists so the pipeline runs end to end before the real resolver (E3)
lands. Gids look like ``trk-<camera_id>-<track_id>`` and are *not* persistent.
"""

from __future__ import annotations

from collections.abc import Sequence

from recognar.core.config import RecognarConfig
from recognar.core.types import Detection, Frame, IdentityObservation, Pose, ResolverResult


class TrackIdResolver:
    def __init__(self, config: RecognarConfig) -> None:
        self._config = config
        self._first_seen: dict[str, float] = {}

    def resolve(
        self,
        frame: Frame,
        pose: Pose | None,
        detections: Sequence[Detection],
    ) -> ResolverResult:
        observations: list[IdentityObservation] = []
        for det in detections:
            policy = self._config.policy_for(det.cls)
            if policy is None or det.track_id is None:
                continue
            gid = f"trk-{frame.camera_id}-{det.track_id}"
            is_new = gid not in self._first_seen
            first_seen = self._first_seen.setdefault(gid, frame.timestamp)
            observations.append(
                IdentityObservation(
                    gid=gid,
                    cls=det.cls,
                    domain=policy.domain,
                    mobility=policy.mobility,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.score,
                    timestamp=frame.timestamp,
                    first_seen=first_seen,
                    last_seen=frame.timestamp,
                    camera_id=frame.camera_id,
                    track_id=det.track_id,
                    is_new=is_new,
                    evidence={"detector": det.score},
                )
            )
        return ResolverResult(observations=observations)

    def reset(self) -> None:
        self._first_seen.clear()
