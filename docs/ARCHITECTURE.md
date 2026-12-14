# Architecture

## Pipeline

```
 camera ─┐
         ├─► Detector (YOLO + tracker) ─► IdentityResolver ─► IdentityEvents ─► OutputSinks ─► client
 pose  ──┘    short-term track_id            │        │
 (odom / rtabmap / GPS)                      ▼        ▼
                                     LandmarkMap   Gallery
                                     (static)      (dynamic, persistent embeddings)
```

1. A `FrameSource` yields `Frame`s; a `PoseSource` gives the camera `Pose` at each timestamp.
2. The `Detector` returns `Detection`s with a short-term `track_id`.
3. The `IdentityResolver` looks up the `ClassPolicy` of each detection's class:
   - **static / semi_static** → project the detection to world coordinates
     (depth sensor → multi-view triangulation → ground plane) and associate it with the
     `LandmarkMap` by class and radius. Semi-static landmarks also run a lifecycle
     (`ACTIVE → NOT_SEEN → GONE`).
   - **dynamic** → run the `Embedder`s for the class's modalities, query the `Gallery`, fuse
     the scores (face is long-term evidence, body/clothes decays over hours), apply open-set
     thresholds, and solve a per-frame assignment so two tracks never share a gid.
4. The resolver returns `IdentityObservation`s; `core/events.py` (`EventEmitter`) turns them
   into visibility `IdentityEvent`s (new, updated, reappeared, lost, enrolled/unknown), adds
   any resolver-only events (e.g. `state_changed`), and `core/pipeline.py` delivers them to
   each configured `OutputSink` (`outputs/registry.py`).

The default resolver is `resolver/identity_resolver.py` (`PersistentResolver`, built from
the config by `resolver/builder.py`); see `docs/modules/resolver.md`. With
`resolver.persistent: false` the pipeline falls back to `TrackIdResolver` (gid =
`trk-<camera>-<track_id>`, plain tracker ids with no persistence).

Camera and poses: `camera.intrinsics` (pinhole, pixels) and `camera.mount` (body -> camera,
ROS body convention) in the config; `recognar.sources.pose.open_pose_source` reads a TUM
trajectory (rtabmap, odometry) or a GPS CSV (ENU around `spatial.geo_origin`). Enrolment
from photos: `recognar.enroll.enroll_photos` / `recognar enroll`.

Module documentation: `docs/modules/` (resolver, gallery, spatial, person, pet, generic,
outputs, evaluation).

Identity decisions are made per *track*, not per frame: once a track is confirmed as a gid,
it keeps it and is re-verified every `reverify_every_n_frames` frames. Embeddings are only
computed when needed, which keeps the cost on edge devices low.

## Contracts

All shared types live in `src/recognar/core/types.py`; module interfaces (Python
`Protocol`s) in `src/recognar/core/interfaces.py`; configuration in
`src/recognar/core/config.py`. These are the boundary between work packages.

| Interface | Responsibility |
|---|---|
| `FrameSource` | video file, camera, rosbag, ROS topic |
| `PoseSource` | odometry, rtabmap, GPS (ENU) |
| `Detector` | YOLO + ByteTrack/BoT-SORT |
| `Embedder` | one appearance modality (face, body, pet body, pet face, generic) |
| `IdentityResolver` | detections (+ pose) -> `ResolverResult` (observations + resolver-only events) |
| `Gallery` | persistent dynamic identities + prototypes, enrolment, erasure |
| `LandmarkMap` | persistent static identities in world coordinates, re-anchoring |
| `OutputSink` | JSONL, Python callbacks, MQTT, WebSocket, ROS 2 |

### Global ids

`gid`s are `<prefix>-<26 hex>` (`per-`, `pet-`, `obj-`, `lmk-`), time-ordered, generated in
`core/ids.py`. A gid is never reused.

### Events

| Event | Meaning |
|---|---|
| `new_identity` | first time this identity is observed |
| `updated` | routine observation of a visible identity |
| `reappeared` | known identity back after more than `reappear_after_s` |
| `lost` | not visible for more than `lost_after_s` |
| `enrolled_match` | matched an identity the client enrolled |
| `unknown_present` | a non-enrolled dynamic identity is visible |
| `state_changed` | semi-static lifecycle transition |

## Repository layout and ownership

| Path | Owner |
|---|---|
| `src/recognar/core/` | integrator (E0) |
| `src/recognar/sources/video.py` (files + cameras), `rosbag.py` | E1 |
| `src/recognar/sources/pose_*.py`, `src/recognar/spatial/` | WP-B |
| `src/recognar/detect/`, `src/recognar/cli.py` | E1 |
| `src/recognar/outputs/jsonl.py`, `outputs/registry.py`, `resolver/passthrough.py` | E1 |
| `src/recognar/outputs/` (others), `ros2/` | WP-F |
| `src/recognar/gallery/`, `src/recognar/privacy/` | WP-A |
| `src/recognar/embed/face.py`, `person_body.py`, `quality.py` | WP-C |
| `src/recognar/embed/pet.py` | WP-D |
| `src/recognar/embed/generic.py` | WP-E |
| `src/recognar/resolver/` | E3 |
| `eval/`, `tests/fixtures/` | WP-G |
| `configs/scenarios/`, `examples/` | E4 |

## Privacy

Face and body embeddings are biometric data (GDPR art. 9). Defaults: everything stays on
the device, only embeddings are stored (no images), optional encryption at rest,
per-identity deletion and configurable retention for non-enrolled identities.

## Licensing notes

Ultralytics YOLO is AGPL-3.0; several public face-recognition weights (e.g. InsightFace
model zoo) are non-commercial. Every downloadable model records its licence in
`recognar.weights.WEIGHTS` (shown by `recognar weights list` and in the README, "Models and
data"); a new model is added there, with its licence, before any config uses it.
