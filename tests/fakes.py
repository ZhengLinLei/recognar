"""Minimal in-memory implementations of the core interfaces.

Work packages use these to test their module without depending on another WP's code.
They favour clarity over speed and implement only what the contracts promise.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from recognar.core.ids import new_gid, new_landmark_gid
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
)


class ListFrameSource:
    def __init__(self, frames: Sequence[Frame]) -> None:
        self._frames = list(frames)

    def frames(self) -> Iterator[Frame]:
        yield from self._frames

    def close(self) -> None:
        self._frames.clear()


class StaticPoseSource:
    """Returns the same pose for every timestamp."""

    def __init__(self, T_world_cam: FloatArray | None = None, frame_id: str = "map") -> None:
        self._T = np.eye(4) if T_world_cam is None else T_world_cam
        self._frame_id = frame_id

    @property
    def frame_id(self) -> str:
        return self._frame_id

    def pose_at(self, timestamp: float) -> Pose | None:
        return Pose(timestamp=timestamp, T_world_cam=self._T, frame_id=self._frame_id)


class ScriptedDetector:
    """Returns pre-recorded detections keyed by frame timestamp."""

    def __init__(self, script: dict[float, list[Detection]], names: Sequence[str]) -> None:
        self._script = script
        self._names = list(names)

    @property
    def class_names(self) -> Sequence[str]:
        return self._names

    def detect(self, frame: Frame) -> list[Detection]:
        return list(self._script.get(frame.timestamp, []))

    def reset(self) -> None:
        pass


class InMemoryGallery:
    """Brute-force gallery: every sample is a prototype."""

    def __init__(self) -> None:
        self._records: dict[str, IdentityRecord] = {}
        self._protos: dict[str, list[Embedding]] = {}

    def create_identity(
        self,
        domain: Domain,
        timestamp: float,
        label: str | None = None,
        enrolled: bool = False,
    ) -> str:
        gid = new_gid(domain)
        self._records[gid] = IdentityRecord(
            gid=gid,
            domain=domain,
            created_at=timestamp,
            last_seen=timestamp,
            label=label,
            enrolled=enrolled,
        )
        self._protos[gid] = []
        return gid

    def add(self, gid: str, embedding: Embedding, timestamp: float) -> None:
        rec = self._records[gid]
        self._protos[gid].append(embedding)
        self._records[gid] = IdentityRecord(
            gid=rec.gid,
            domain=rec.domain,
            created_at=rec.created_at,
            last_seen=max(rec.last_seen, timestamp),
            label=rec.label,
            enrolled=rec.enrolled,
            num_prototypes=len(self._protos[gid]),
            metadata=rec.metadata,
        )

    def query(
        self, embedding: Embedding, k: int = 5, domain: Domain | None = None
    ) -> list[GalleryMatch]:
        matches: list[GalleryMatch] = []
        for gid, protos in self._protos.items():
            if domain is not None and self._records[gid].domain is not domain:
                continue
            scores = [embedding.similarity(p) for p in protos if p.model == embedding.model]
            if scores:
                matches.append(GalleryMatch(gid, max(scores), embedding.modality))
        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:k]

    def get(self, gid: str) -> IdentityRecord | None:
        return self._records.get(gid)

    def list(self, domain: Domain | None = None) -> list[IdentityRecord]:
        return [r for r in self._records.values() if domain is None or r.domain is domain]

    def update(
        self,
        gid: str,
        *,
        label: str | None = None,
        enrolled: bool | None = None,
        last_seen: float | None = None,
    ) -> None:
        rec = self._records[gid]
        self._records[gid] = IdentityRecord(
            gid=rec.gid,
            domain=rec.domain,
            created_at=rec.created_at,
            last_seen=rec.last_seen if last_seen is None else last_seen,
            label=rec.label if label is None else label,
            enrolled=rec.enrolled if enrolled is None else enrolled,
            num_prototypes=rec.num_prototypes,
            metadata=rec.metadata,
        )

    def merge(self, keep_gid: str, drop_gid: str) -> None:
        for emb in self._protos.pop(drop_gid):
            self.add(keep_gid, emb, self._records[keep_gid].last_seen)
        del self._records[drop_gid]

    def delete(self, gid: str) -> None:
        self._records.pop(gid, None)
        self._protos.pop(gid, None)


class InMemoryLandmarkMap:
    """Euclidean nearest-landmark association with a fixed radius per class."""

    def __init__(self, radius_m: dict[str, float], frame_id: str = "map") -> None:
        self._radius = radius_m
        self._frame_id = frame_id
        self._lms: dict[str, Landmark] = {}

    @property
    def frame_id(self) -> str:
        return self._frame_id

    def associate(
        self, cls: str, position: FloatArray, covariance: FloatArray | None = None
    ) -> LandmarkMatch | None:
        radius = self._radius.get(cls, 1.0)
        best: LandmarkMatch | None = None
        for lm in self._lms.values():
            if lm.cls != cls:
                continue
            dist = float(np.linalg.norm(lm.position - position))
            if dist <= radius and (best is None or dist < best.distance):
                best = LandmarkMatch(lm.gid, dist, 1.0 - dist / radius)
        return best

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
        if gid is None or gid not in self._lms:
            gid = gid or new_landmark_gid()
            self._lms[gid] = Landmark(
                gid=gid,
                cls=cls,
                position=np.asarray(position, dtype=np.float64),
                frame_id=self._frame_id,
                first_seen=timestamp,
                last_seen=timestamp,
                num_observations=1,
                anchor=anchor,
            )
            return gid
        lm = self._lms[gid]
        n = lm.num_observations
        self._lms[gid] = Landmark(
            gid=gid,
            cls=lm.cls,
            position=(lm.position * n + position) / (n + 1),
            frame_id=lm.frame_id,
            first_seen=lm.first_seen,
            last_seen=max(lm.last_seen, timestamp),
            num_observations=n + 1,
            state=LandmarkState.ACTIVE,
            anchor=anchor or lm.anchor,
            label=lm.label,
        )
        return gid

    def get(self, gid: str) -> Landmark | None:
        return self._lms.get(gid)

    def in_view(
        self, pose: Pose, max_range_m: float, *, intrinsics: CameraIntrinsics | None = None
    ) -> list[Landmark]:
        cam = pose.translation
        return [lm for lm in self._lms.values() if np.linalg.norm(lm.position - cam) <= max_range_m]

    def set_state(self, gid: str, state: LandmarkState, timestamp: float) -> None:
        lm = self._lms[gid]
        self._lms[gid] = Landmark(
            gid=lm.gid,
            cls=lm.cls,
            position=lm.position,
            frame_id=lm.frame_id,
            first_seen=lm.first_seen,
            last_seen=lm.last_seen,
            num_observations=lm.num_observations,
            state=state,
            covariance=lm.covariance,
            anchor=lm.anchor,
            label=lm.label,
        )

    def reanchor(self, anchor_poses: dict[str, Pose]) -> None:
        pass

    def delete(self, gid: str) -> None:
        self._lms.pop(gid, None)


class ListSink:
    def __init__(self) -> None:
        self.events: list[IdentityEvent] = []
        self.closed = False

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        self.events.extend(events)

    def close(self) -> None:
        self.closed = True


class RandomEmbedder:
    """Deterministic per-track embeddings: same track_id -> same vector."""

    def __init__(self, modality: Modality = Modality.GENERIC, dim: int = 64) -> None:
        self._modality = modality
        self._dim = dim

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def model_name(self) -> str:
        return f"random@{self._dim}"

    def supports(self, cls: str) -> bool:
        return True

    def embed(self, frame: Frame, detections: Sequence[Detection]) -> list[Embedding | None]:
        out: list[Embedding | None] = []
        for det in detections:
            if det.track_id is None:
                out.append(None)
                continue
            rng = np.random.default_rng(det.track_id)
            out.append(
                Embedding.from_raw(rng.standard_normal(self._dim), self.model_name, self._modality)
            )
        return out
