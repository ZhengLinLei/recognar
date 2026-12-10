# Resolver (`recognar.resolver`)

The resolver turns tracked detections into **persistent identities**. It is the stage
between the detector/tracker and the event emitter:

```
Detections (track_id) ──► PersistentResolver ──► IdentityObservations (+ STATE_CHANGED events)
                              │            │
                         Gallery      LandmarkMap (via SpatialEngine)
                        (dynamic)       (static / semi-static)
```

| Module | Contents |
|---|---|
| `identity_resolver.py` | `PersistentResolver` |
| `track_state.py` | per-track short-term state (`TrackState`) |
| `fusion.py` | multimodal score fusion (`fuse`) |
| `builder.py` | `build_resolver(config)`, `build_embedders(config)` |
| `passthrough.py` | `TrackIdResolver` (tracker ids, not persistent; `resolver.persistent: false`) |

## Dynamic identities (people, pets, moving objects)

Identity is decided **per track**, not per frame.

1. **Evidence.** While a track is undecided, every frame in which its box is not occluded
   (`max_overlap`) its embeddings (one per configured modality whose embedder supports
   the class) are compared with the gallery (`query_k` candidates per modality) and the
   scores are fused (see below). The track keeps, per candidate gid, the mean fused score
   over its observed frames (frames where the candidate did not show up count as 0).
2. **Decision** after `confirm_frames` observed frames:
   - best mean ≥ `accept_threshold` → that identity;
   - best mean < `reject_threshold` → a **new** identity;
   - in between → wait for more evidence; after `max_pending_frames` frames → new identity
     (a split is recoverable, a false merge is not). Tracks of classes with no embedder,
     or that stay occluded, are also decided as new identities.
   - leaves while undecided (seen ≥ `confirm_frames` frames, gone `lost_after_s`) → decided
     now, matched if the evidence already passes `accept_threshold`, otherwise new, and
     reported once with its last box and time (`decide_on_loss: true`). Without this, a
     stranger walking past in under `max_pending_frames` frames would raise no alert.
   A decided track that reappears after more than `lost_after_s` is identified again from
   scratch: trackers can hand a returning id to a different person.
   Tracks decided in the same frame are matched jointly (Hungarian) and a gid held by
   another live track is never given out, so people seen together never share a gid.
3. **Gallery update.** On decision the track's samples are added to the gallery (which
   keeps a bounded, diverse set of prototypes per identity and model).
4. **Re-verification** every `reverify_every_n_frames`: the track's own gid is scored
   again; samples scoring ≥ `accept_threshold` refresh the gallery; after
   `reverify_failures` consecutive scores < `reject_threshold` the track is re-identified
   from scratch (the tracker swapped ids).
5. Undecided tracks produce **no observations**, so clients only ever see decided gids and
   one-frame false detections never become identities.

### Fusion

`fused(gid) = Σ w_m q_m d_m s_m / Σ w_m q_m d_m` over the modalities in which `gid` was
returned: `w_m` = `modality_weights`, `q_m` = embedding quality, `s_m` = cosine clipped
to [0, 1], `d_m` = `0.5 ** (age / body_half_life_s)` for `BODY` only (clothes change from
day to day; `age` = time since the candidate was last seen). A modality where the candidate
does not appear is left out of its mean (neutral), so an identity enrolled with body
samples only can still be matched while a face is visible.

### Per-model score calibration

Embedding models score on different scales: on LFW, SFace never exceeds 0.41 for two
different people, while DINOv2 on dog faces reaches 0.72 at FAR 0.1 %. A single pair of
thresholds cannot fit both, and fusing raw scores would let the higher-scaled model
dominate. So `accept_threshold` / `reject_threshold` define a **shared decision scale**,
and each model declares where its raw cosine sits on it:

```yaml
embedders:
  - kind: face_onnx
    options: {...}
    calibration: {accept: 0.41, reject: 0.21}   # raw SFace cosines
```

Raw scores are mapped piecewise-linearly through (0, 0), (`reject`, `reject_threshold`),
(`accept`, `accept_threshold`), (1, 1) before fusion (`fusion.calibrate`). Models without a
calibration are used raw. `build_resolver(config, embedders=...)` keeps the calibrations
of `config.embedders` when the embedders are given in the same order (as built by
`build_embedders(config)`); other embedders passed in code are calibrated with
`resolver.score_calibration` (keyed by model name or a prefix of it) or the
`calibrations=` argument of `PersistentResolver`.

How to choose the anchors: on labelled pairs, `accept` = raw score at the target false
accept rate, `reject` = raw score at the target false reject rate
(`eval.metrics.reid.select_resolver_thresholds(genuine, impostor, target_far, target_frr)`).
Measured values: SFace on LFW (`docs/modules/person.md`), DINOv2 on DogFaceNet
(`docs/modules/pet.md`); the colour histogram on synthetic crops is about 0.95 / 0.85.

## Static and semi-static identities

Delegated to `recognar.spatial.SpatialEngine`: world projection with the camera pose, class
+ radius association with the `LandmarkMap` (a landmark is only created after
`min_observations`), and the semi-static lifecycle, whose transitions are returned as
`STATE_CHANGED` events. Without a pose these detections are skipped (warned once).

## Configuration

```yaml
resolver:
  persistent: true          # false = plain tracker ids (TrackIdResolver)
  accept_threshold: 0.6
  reject_threshold: 0.4
  confirm_frames: 3
  max_pending_frames: 15
  decide_on_loss: true
  reverify_every_n_frames: 30
  reverify_failures: 2
  max_overlap: 0.3
  score_calibration: {}     # model name prefix -> {accept, reject}
  track_ttl_s: 5.0
  query_k: 5
embedders:                   # see recognar/resolver/builder.py for every kind
  - kind: face_onnx
    options: {detector: yunet, detector_path: ..., recognizer_path: ..., preset: sface}
  - kind: body_onnx
    options: {model_path: ...}
```

`build_resolver(config, embedders=..., gallery=..., landmark_map=...)` builds everything
from the config; pass objects to override (tests, custom embedders).

## Results (synthetic long-term benchmark)

`python -m eval.runners.tracking_bench --synthetic --restart-track-ids --frames 600
--resolver <factory>`: 3 sessions one day apart, two visits per identity per session,
occlusions, tracker ids restarting every session, the resolver rebuilt (process restart)
between sessions.

| Resolver | identities | re-ID after absence | false merges | IDF1 |
|---|---|---|---|---|
| `passthrough` (E1 baseline) | 6 / 40 | 0.00 / 0.00 | 0.80–0.83 / 0.88–0.97 | 0.26–0.33 / 0.23 |
| persistent + oracle appearance | 6 / 40 | 1.00 / 0.94–0.96 | 0.00 / 0.00 | 0.92 / 0.90 |
| persistent + colour histogram, calibrated thresholds | 6 / 40 | 0.96–1.00 / 0.73–0.86 | 0.00 / 0.18–0.20 | 0.89–0.92 / 0.70–0.77 |
| persistent + colour histogram, default thresholds | 6 / 40 | 1.00 / 0.64–0.74 | 0.00 / 0.62–0.67 | 0.91 / 0.48–0.56 |

(ranges over seeds 0 and 1). The oracle embedder recovers the true identity from the crop
colour, so it measures the resolver's own ceiling: no false merges. The remaining
histogram errors come from identities with nearly identical colours, i.e. the embedder.
Factories: `eval.runners.resolvers:{persistent_oracle, persistent_hist_calibrated,
persistent_hist}`.

On the real pedestrian clip (`tests/fixtures/vtest.avi`, YOLO11n + ByteTrack), the
histogram embedder reduces 36 tracker identities to 20; there is no ground truth for that
clip, so the correctness of those merges is not measured.

## Limitations

- Real accuracy depends on the embedders, whose weights are not shipped yet.
- Calibration is per model, measured on public benchmarks (LFW, DogFaceNet), not on the
  deployment camera; re-measure on your own footage when possible.
- Identities are never merged automatically after the fact (`Gallery.merge` exists for
  manual or future use).
- One resolver per gallery file (the gallery's in-memory index is per process).
