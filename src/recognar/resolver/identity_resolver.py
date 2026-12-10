"""The persistent identity resolver (stage E3): the core of Recognar.

For every frame it turns tracked detections into persistent identities:

* **static / semi-static classes** go to the ``SpatialEngine``: projected into the world
  with the camera pose and associated with the ``LandmarkMap`` (same class within the
  class radius -> same gid). Semi-static lifecycle transitions become ``STATE_CHANGED``
  events.
* **dynamic classes** are re-identified by appearance against the ``Gallery``:

  1. Each track accumulates fused multimodal scores (``fusion.fuse``) over its frames.
  2. After ``confirm_frames`` observed frames the track is decided: mean score of the best
     candidate >= ``accept_threshold`` -> that identity; < ``reject_threshold`` -> a new
     identity; in between -> keep collecting evidence, and after ``max_pending_frames`` a
     new identity (a false merge is worse than a split). A track that leaves while still
     undecided is decided the same way once gone ``lost_after_s`` (``decide_on_loss``) and
     reported with its last detection, so short visits are never silently dropped.
  3. Tracks decided in the same frame are assigned jointly (Hungarian) and never to a gid
     already held by another live track, so two people visible together never share a gid.
  4. A confirmed track that reappears after more than ``lost_after_s`` is identified again
     (trackers may hand a returning id to someone else). Confirmed tracks are re-verified
     every ``reverify_every_n_frames``; a track whose own
     gid keeps scoring below ``reject_threshold`` (a tracker id switch) is re-identified
     from scratch. Good verification samples refresh the gallery.

Undecided tracks produce no observation, so detections seen for fewer than
``confirm_frames`` frames never become identities and clients only ever see decided gids.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from recognar.core.config import ClassPolicy, RecognarConfig, ScoreCalibration
from recognar.core.interfaces import Embedder, Gallery, LandmarkMap
from recognar.core.timing import StageTimer
from recognar.core.types import (
    Detection,
    Domain,
    Embedding,
    Frame,
    GalleryMatch,
    IdentityEvent,
    IdentityObservation,
    Mobility,
    Pose,
    ResolverResult,
)
from recognar.privacy.retention import SECONDS_PER_DAY
from recognar.resolver.fusion import (
    FusedScore,
    ModalityEvidence,
    calibrate,
    find_calibration,
    fuse,
)
from recognar.resolver.track_state import TrackKey, TrackState
from recognar.spatial.assignment import linear_assignment
from recognar.spatial.engine import SpatialEngine
from recognar.spatial.lifecycle import transition_event

log = logging.getLogger(__name__)


def _covered_fraction(boxes: Sequence[np.ndarray]) -> list[float]:
    """For each box, the largest fraction of its area covered by any other box."""
    n = len(boxes)
    if n < 2:
        return [0.0] * n
    b = np.asarray(boxes, dtype=np.float64).reshape(n, 4)
    x1 = np.maximum(b[:, None, 0], b[None, :, 0])
    y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2])
    y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    np.fill_diagonal(inter, 0.0)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    return [float(v) for v in (inter.max(axis=1) / area)]


RETENTION_CHECK_S = 3600.0


class PersistentResolver:
    """``IdentityResolver`` backed by a ``Gallery`` (dynamic) and a ``LandmarkMap`` (static).

    Args:
        config: full configuration (class policies, resolver and spatial settings).
        embedders: appearance embedders; for each dynamic detection the resolver runs those
            that ``supports`` its class and whose modality is in the class policy's
            ``effective_modalities()``.
        gallery: persistent store of dynamic identities (required if any class is dynamic).
        landmark_map: persistent store of static identities (required if any class is
            static / semi-static).
        spatial_engine: optional pre-built engine (else built from ``landmark_map``).
    """

    def __init__(
        self,
        config: RecognarConfig,
        embedders: Sequence[Embedder] = (),
        gallery: Gallery | None = None,
        landmark_map: LandmarkMap | None = None,
        spatial_engine: SpatialEngine | None = None,
        calibrations: Mapping[str, ScoreCalibration] | None = None,
    ) -> None:
        """``calibrations`` (model name or prefix -> calibration) extend
        ``config.resolver.score_calibration``; ``build_resolver`` passes the ones declared
        on ``config.embedders``."""
        self.config = config
        self.cfg = config.resolver
        self.embedders = list(embedders)
        self.gallery = gallery
        self.landmark_map = landmark_map
        policies = [*config.classes.values()]
        if config.default_policy is not None:
            policies.append(config.default_policy)
        if gallery is None and any(p.mobility is Mobility.DYNAMIC for p in policies):
            raise ValueError("a Gallery is required for dynamic classes")
        if spatial_engine is None and landmark_map is not None:
            spatial_engine = SpatialEngine(
                landmark_map,
                config.classes,
                config.spatial,
                default_policy=config.default_policy,
            )
        if spatial_engine is None and any(p.mobility is not Mobility.DYNAMIC for p in policies):
            raise ValueError("a LandmarkMap is required for static / semi-static classes")
        self.spatial = spatial_engine
        if not self.embedders and any(p.mobility is Mobility.DYNAMIC for p in policies):
            log.warning(
                "no embedders configured: dynamic identities cannot be re-identified "
                "(every track becomes a new identity)"
            )

        self._calibration_table = {**self.cfg.score_calibration, **(calibrations or {})}
        self._calibration_cache: dict[str, ScoreCalibration | None] = {}
        for emb in self.embedders:
            cal = self._calibration(emb.model_name)
            log.info(
                "embedder %s: %s",
                emb.model_name,
                f"calibrated (reject {cal.reject}, accept {cal.accept})" if cal else "raw scores",
            )

        self.timer = StageTimer()
        """Latency of the resolver's own stages (``Pipeline.profile`` reports them)."""

        self._tracks: dict[TrackKey, TrackState] = {}
        self._created: set[str] = set()
        """Gids created during this run (``is_new`` for the event emitter)."""

        self._landmark_first: dict[str, float] = {}
        self._last_retention: float | None = None
        self._warned_no_pose = False

    # --- IdentityResolver ----------------------------------------------------------------

    def _apply_retention(self, t: float) -> None:
        """``gallery.retention_days``: forget non-enrolled identities not seen within the
        window, at the first frame and then every ``RETENTION_CHECK_S`` of robot time.
        Timestamps going backwards (a recording starting at 0) never delete anything."""
        if self.gallery is None or self.config.gallery.retention_days is None:
            return
        if self._last_retention is not None and t - self._last_retention < RETENTION_CHECK_S:
            return
        self._last_retention = t
        live = {tr.gid for tr in self._tracks.values() if tr.gid is not None}
        cutoff = t - self.config.gallery.retention_days * SECONDS_PER_DAY
        stale = [
            r.gid
            for r in self.gallery.list()
            if not r.enrolled and r.last_seen < cutoff and r.gid not in live
        ]
        for gid in stale:
            self.gallery.delete(gid)
        if stale:
            log.info(
                "retention: forgot %d identities not seen for %d days",
                len(stale),
                self.config.gallery.retention_days,
            )

    def resolve(
        self,
        frame: Frame,
        pose: Pose | None,
        detections: Sequence[Detection],
    ) -> ResolverResult:
        self._apply_retention(frame.timestamp)
        dynamic: list[Detection] = []
        static: list[Detection] = []
        for det in detections:
            policy = self.config.policy_for(det.cls)
            if policy is None:
                continue
            (dynamic if policy.mobility is Mobility.DYNAMIC else static).append(det)

        observations: list[IdentityObservation] = []
        events: list[IdentityEvent] = []
        if dynamic:
            observations.extend(self._resolve_dynamic(frame, dynamic))
        if self.cfg.decide_on_loss:
            observations.extend(self._decide_departed(frame))
        if self.spatial is not None:
            obs, evs = self._resolve_static(frame, pose, static)
            observations.extend(obs)
            events.extend(evs)
        self._expire_tracks(frame.timestamp)
        return ResolverResult(observations=observations, events=events)

    def reset(self) -> None:
        for track in self._tracks.values():
            self._touch_gallery(track)
        self._tracks.clear()
        if self.spatial is not None:
            self.spatial.reset()

    def close(self) -> None:
        """Flush ``last_seen`` of live tracks and close the persistent stores."""
        self.reset()
        for store in (self.gallery, self.landmark_map):
            close = getattr(store, "close", None)
            if callable(close):
                close()

    # --- dynamic identities ------------------------------------------------------------

    def _resolve_dynamic(
        self, frame: Frame, detections: Sequence[Detection]
    ) -> list[IdentityObservation]:
        t = frame.timestamp
        active: list[tuple[TrackState, Detection]] = []
        for det in detections:
            if det.track_id is None:
                continue  # identity is decided per track: untracked detections are skipped
            track = self._track_for((frame.camera_id, det.track_id), det.cls, t)
            track.last_seen = t
            track.last_detection = det
            track.frames += 1
            if track.gid is not None:
                track.frames_since_verify += 1
            active.append((track, det))

        # Which tracks need appearance evidence this frame? Occluded ones are postponed:
        # their crop also shows whoever is in front of them.
        covered = _covered_fraction([d.bbox_xyxy for d in detections])
        clear = {
            id(d) for d, c in zip(detections, covered, strict=True) if c <= self.cfg.max_overlap
        }
        need = [
            (tr, det)
            for tr, det in active
            if (tr.gid is None or tr.frames_since_verify >= self.cfg.reverify_every_n_frames)
            and id(det) in clear
        ]
        budget = self.cfg.max_embeddings_per_frame
        if budget is not None and len(need) > budget:
            # Undecided tracks with the least evidence first, then overdue re-verifications.
            need.sort(
                key=lambda td: (
                    (0, td[0].observed) if td[0].gid is None else (1, -td[0].frames_since_verify)
                )
            )
            need = need[:budget]
        embeddings = self._embed(frame, need)

        for (track, _det), embs in zip(need, embeddings, strict=True):
            if track.gid is None:
                self._accumulate(track, embs, t)
            else:
                self._reverify(track, embs, t)
                if track.gid is None:  # verification failed: start over
                    self._accumulate(track, embs, t)

        # Every undecided track may be due (also occluded ones that got no embedding).
        deciding = [tr for tr, _ in active if tr.gid is None and self._ready(tr)]
        if deciding:
            self._decide(deciding, t)

        out: list[IdentityObservation] = []
        for track, det in active:
            if track.gid is not None:
                out.append(self._observation(track, det, frame))
        return out

    def _track_for(self, key: TrackKey, cls: str, t: float) -> TrackState:
        track = self._tracks.get(key)
        if track is None or track.cls != cls:
            policy = self.config.policy_for(cls)
            assert policy is not None
            track = TrackState(key, cls, policy, first_seen=t, last_seen=t)
            self._tracks[key] = track
        elif track.gid is not None and t - track.last_seen > self.cfg.lost_after_s:
            # Back after a gap: trackers may hand a returning id to someone else, so
            # identify again instead of trusting the old decision.
            self._touch_gallery(track)
            track.restart_identification()
        return track

    def _decide_departed(self, frame: Frame) -> list[IdentityObservation]:
        """Decide undecided tracks that left (see ``ResolverConfig.decide_on_loss``); one
        observation each, at the time and place they were last seen."""
        t = frame.timestamp
        gone_after = min(self.cfg.lost_after_s, self.cfg.track_ttl_s)
        departed = [
            tr
            for tr in self._tracks.values()
            if tr.gid is None
            and tr.frames >= self.cfg.confirm_frames
            and tr.last_detection is not None
            and t - tr.last_seen >= gone_after
        ]
        if not departed:
            return []
        self._decide(departed, t, force=True)
        out = []
        for tr in departed:
            assert tr.last_detection is not None
            log.debug("track %s decided after leaving -> %s", tr.key, tr.gid)
            last = Frame(frame.image, tr.last_seen, camera_id=tr.key[0])
            out.append(self._observation(tr, tr.last_detection, last))
        return out

    def _embedders_for(self, policy: ClassPolicy, cls: str) -> list[Embedder]:
        wanted = set(policy.effective_modalities())
        return [e for e in self.embedders if e.modality in wanted and e.supports(cls)]

    def _embed(
        self, frame: Frame, need: Sequence[tuple[TrackState, Detection]]
    ) -> list[list[Embedding]]:
        """Embeddings per needed track, one batched call per embedder."""
        out: list[list[Embedding]] = [[] for _ in need]
        by_embedder: dict[int, list[int]] = {}
        for i, (track, det) in enumerate(need):
            for emb in self._embedders_for(track.policy, det.cls):
                by_embedder.setdefault(id(emb), []).append(i)
        for embedder in self.embedders:
            idx = by_embedder.get(id(embedder))
            if not idx:
                continue
            with self.timer.stage(f"embed:{embedder.model_name}"):
                results = embedder.embed(frame, [need[i][1] for i in idx])
            for i, e in zip(idx, results, strict=True):
                if e is not None:
                    out[i].append(e)
        return out

    def _score(self, embs: Sequence[Embedding], domain: Domain, t: float) -> dict[str, FusedScore]:
        assert self.gallery is not None
        k = self.cfg.query_k
        evidence = [
            ModalityEvidence(e, self._calibrated(e, self._query(e, k, domain))) for e in embs
        ]
        return fuse(
            evidence,
            self.cfg.modality_weights,
            age_s=lambda gid: self._age(gid, t),
            body_half_life_s=self.cfg.body_half_life_s,
        )

    def _query(self, emb: Embedding, k: int, domain: Domain) -> list[GalleryMatch]:
        assert self.gallery is not None
        with self.timer.stage("gallery_query"):
            return self.gallery.query(emb, k=k, domain=domain)

    def _calibration(self, model_name: str) -> ScoreCalibration | None:
        if model_name not in self._calibration_cache:
            self._calibration_cache[model_name] = find_calibration(
                model_name, self._calibration_table
            )
        return self._calibration_cache[model_name]

    def _calibrated(self, emb: Embedding, matches: Sequence[GalleryMatch]) -> list[GalleryMatch]:
        cal = self._calibration(emb.model)
        if cal is None:
            return list(matches)
        a, r = self.cfg.accept_threshold, self.cfg.reject_threshold
        return [replace(m, score=calibrate(m.score, cal, a, r)) for m in matches]

    def _age(self, gid: str, t: float) -> float | None:
        assert self.gallery is not None
        rec = self.gallery.get(gid)
        return None if rec is None else max(0.0, t - rec.last_seen)

    def _accumulate(self, track: TrackState, embs: Sequence[Embedding], t: float) -> None:
        if not embs:
            return
        track.observed += 1
        track.samples.extend(embs)
        for gid, fs in self._score(embs, track.policy.domain, t).items():
            track.score_sums[gid] = track.score_sums.get(gid, 0.0) + fs.score
            best = track.best_evidence.get(gid)
            if best is None or fs.score >= max(best.values(), default=0.0):
                track.best_evidence[gid] = fs.evidence

    def _ready(self, track: TrackState) -> bool:
        if track.observed >= self.cfg.confirm_frames:
            return True
        if track.frames >= self.cfg.confirm_frames and not self._embedders_for(
            track.policy, track.cls
        ):
            return True  # no appearance evidence will ever come: decide (new identity)
        return track.frames >= self.cfg.max_pending_frames

    def _held_gids(self, exclude: TrackState, t: float) -> set[str]:
        """Gids held by other live tracks (seen within ``lost_after_s``)."""
        return {
            tr.gid
            for tr in self._tracks.values()
            if tr is not exclude
            and tr.gid is not None
            and t - tr.last_seen <= self.cfg.lost_after_s
        }

    def _decide(self, tracks: Sequence[TrackState], t: float, *, force: bool = False) -> None:
        """``force``: every track gets an identity now (ambiguous ones a new one)."""
        accept, reject = self.cfg.accept_threshold, self.cfg.reject_threshold
        timed_out = {
            id(tr)
            for tr in tracks
            if force
            or tr.frames >= self.cfg.max_pending_frames
            or not self._embedders_for(tr.policy, tr.cls)
        }

        # Candidate gids each track may take (above accept, not held by another live track).
        options: list[dict[str, float]] = []
        for tr in tracks:
            held = self._held_gids(tr, t)
            options.append({g: s for g, s in tr.ranked() if s >= accept and g not in held})
        gids = sorted({g for o in options for g in o})
        assigned: dict[int, str] = {}
        if gids:
            cost = np.full((len(tracks), len(gids)), np.inf)
            for i, o in enumerate(options):
                for j, g in enumerate(gids):
                    if g in o:
                        cost[i, j] = -o[g]
            for i, j in linear_assignment(cost):
                assigned[i] = gids[j]

        for i, tr in enumerate(tracks):
            if i in assigned:
                self._confirm(tr, assigned[i], tr.mean_score(assigned[i]), t)
                continue
            ranked = tr.ranked()
            best = ranked[0][1] if ranked else 0.0
            if best < reject or id(tr) in timed_out:
                self._create(tr, best, t)
            # else: ambiguous (or best candidate taken by another track) -> keep waiting

    def _create(self, track: TrackState, best_other: float, t: float) -> None:
        assert self.gallery is not None
        gid = self.gallery.create_identity(track.policy.domain, t)
        self._created.add(gid)
        log.debug("track %s -> new identity %s (best other %.2f)", track.key, gid, best_other)
        self._confirm(track, gid, 1.0 - best_other, t, created=True)

    def _confirm(
        self, track: TrackState, gid: str, confidence: float, t: float, created: bool = False
    ) -> None:
        assert self.gallery is not None
        track.gid = gid
        track.confidence = float(min(max(confidence, 0.0), 1.0))
        track.evidence = {} if created else dict(track.best_evidence.get(gid, {}))
        track.evidence["fused"] = round(track.confidence, 4)
        for emb in track.samples:
            self.gallery.add(gid, emb, t)
        track.samples.clear()
        self.gallery.update(gid, last_seen=t)
        track.record = self.gallery.get(gid)
        track.frames_since_verify = 0
        track.verify_failures = 0

    def _reverify(self, track: TrackState, embs: Sequence[Embedding], t: float) -> None:
        assert self.gallery is not None and track.gid is not None
        track.frames_since_verify = 0
        if not embs:
            return
        own = self._score(embs, track.policy.domain, t).get(track.gid)
        score = 0.0 if own is None else own.score
        if score < self.cfg.reject_threshold:
            track.verify_failures += 1
            if track.verify_failures >= self.cfg.reverify_failures:
                log.debug("track %s no longer matches %s: re-identifying", track.key, track.gid)
                self._touch_gallery(track)
                track.restart_identification()
            return
        track.verify_failures = 0
        if score >= self.cfg.accept_threshold:
            for emb in embs:
                self.gallery.add(track.gid, emb, t)
        self.gallery.update(track.gid, last_seen=t)
        track.record = self.gallery.get(track.gid)

    def _observation(self, track: TrackState, det: Detection, frame: Frame) -> IdentityObservation:
        assert track.gid is not None
        rec = track.record
        t = frame.timestamp
        first_seen = min(rec.created_at, t) if rec is not None else track.first_seen
        return IdentityObservation(
            gid=track.gid,
            cls=det.cls,
            domain=track.policy.domain,
            mobility=Mobility.DYNAMIC,
            bbox_xyxy=det.bbox_xyxy,
            confidence=track.confidence,
            timestamp=t,
            first_seen=first_seen,
            last_seen=t,
            camera_id=frame.camera_id,
            track_id=det.track_id,
            label=None if rec is None else rec.label,
            is_new=track.gid in self._created,
            is_enrolled=False if rec is None else rec.enrolled,
            evidence=dict(track.evidence),
        )

    def refresh_identity(self, gid: str) -> None:
        """Re-read ``gid`` from the gallery for live tracks, e.g. after it was labelled or
        enrolled while visible, so the next observations carry the new label at once."""
        if self.gallery is None:
            return
        rec = self.gallery.get(gid)
        for track in self._tracks.values():
            if track.gid == gid:
                track.record = rec

    def _touch_gallery(self, track: TrackState) -> None:
        if track.gid is not None and self.gallery is not None:
            self.gallery.update(track.gid, last_seen=track.last_seen)

    def _expire_tracks(self, t: float) -> None:
        stale = [k for k, tr in self._tracks.items() if t - tr.last_seen > self.cfg.track_ttl_s]
        for key in stale:
            self._touch_gallery(self._tracks.pop(key))

    # --- static / semi-static identities ------------------------------------------------

    def _resolve_static(
        self, frame: Frame, pose: Pose | None, detections: Sequence[Detection]
    ) -> tuple[list[IdentityObservation], list[IdentityEvent]]:
        assert self.spatial is not None
        if detections and pose is None and not self._warned_no_pose:
            log.warning("static/semi-static detections but no pose: they cannot be identified")
            self._warned_no_pose = True
        with self.timer.stage("spatial"):
            result = self.spatial.process(frame, pose, detections)
        observations: list[IdentityObservation] = []
        for det, point, asg in zip(detections, result.points, result.assignments, strict=True):
            if asg is None or asg.gid is None:
                continue
            policy = self.config.policy_for(det.cls)
            assert policy is not None
            lm = self.spatial.map.get(asg.gid)
            if asg.is_new:
                self._created.add(asg.gid)
            first = self._landmark_first.setdefault(
                asg.gid, frame.timestamp if lm is None else min(lm.first_seen, frame.timestamp)
            )
            evidence = {"spatial": round(float(asg.score), 4), "distance_m": float(asg.distance)}
            if point is not None:
                evidence["range_m"] = round(float(point.range_m), 3)
            observations.append(
                IdentityObservation(
                    gid=asg.gid,
                    cls=det.cls,
                    domain=policy.domain,
                    mobility=policy.mobility,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=float(min(max(asg.score, 0.0), 1.0)),
                    timestamp=frame.timestamp,
                    first_seen=first,
                    last_seen=frame.timestamp,
                    camera_id=frame.camera_id,
                    track_id=det.track_id,
                    label=None if lm is None else lm.label,
                    is_new=asg.gid in self._created,
                    world_position=asg.position if lm is None else lm.position,
                    state=None if lm is None else lm.state,
                    evidence=evidence,
                )
            )
        events = []
        for tr in result.transitions:
            policy = self.config.policy_for(tr.cls)
            domain = policy.domain if policy is not None else Domain.OBJECT
            events.append(transition_event(tr, domain=domain, camera_id=frame.camera_id))
        return observations, events
