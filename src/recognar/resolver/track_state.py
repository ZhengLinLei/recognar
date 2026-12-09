"""Short-term, per-track state of the persistent resolver.

A *track* is one short-term tracker id on one camera. The resolver accumulates appearance
evidence over several frames of a track before deciding which persistent identity (gid)
it is, then keeps that decision for the rest of the track, re-verifying it now and then.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from recognar.core.config import ClassPolicy
from recognar.core.types import Detection, Embedding, IdentityRecord

TrackKey = tuple[str, int]
"""(camera_id, track_id)."""

MAX_SAMPLES_PER_TRACK = 8


@dataclass(slots=True)
class TrackState:
    key: TrackKey
    cls: str
    policy: ClassPolicy
    first_seen: float
    last_seen: float

    gid: str | None = None
    """Confirmed identity, None while undecided."""

    record: IdentityRecord | None = None
    """Cached gallery record of ``gid`` (label, enrolled, created_at)."""

    confidence: float = 0.0
    evidence: dict[str, float] = field(default_factory=dict)

    frames: int = 0
    """Frames this track was seen (since the last (re)start of identification)."""

    observed: int = 0
    """Frames with at least one usable embedding (since the last (re)start)."""

    score_sums: dict[str, float] = field(default_factory=dict)
    """Sum of fused scores per candidate gid over the observed frames."""

    best_evidence: dict[str, dict[str, float]] = field(default_factory=dict)

    samples: deque[Embedding] = field(default_factory=lambda: deque(maxlen=MAX_SAMPLES_PER_TRACK))
    """Recent embeddings, added to the gallery once the identity is decided."""

    frames_since_verify: int = 0
    verify_failures: int = 0

    last_detection: Detection | None = None
    """Most recent detection of this track (reported if it is decided after it left)."""

    def mean_score(self, gid: str) -> float:
        """Average fused score of ``gid`` over observed frames (absent frames count 0)."""
        if self.observed == 0:
            return 0.0
        return self.score_sums.get(gid, 0.0) / self.observed

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(
            ((g, self.mean_score(g)) for g in self.score_sums), key=lambda x: x[1], reverse=True
        )

    def restart_identification(self) -> None:
        """Forget the decision and the accumulated votes (e.g. tracker id switch)."""
        self.gid = None
        self.record = None
        self.confidence = 0.0
        self.evidence = {}
        self.frames = 0
        self.observed = 0
        self.score_sums.clear()
        self.best_evidence.clear()
        self.samples.clear()
        self.frames_since_verify = 0
        self.verify_failures = 0
