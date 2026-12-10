# API reference (0.1)

Three ways to use Recognar: the **CLI**, the **Python facade** and the **ROS 2 node**
(`ros2/`, see `docs/modules/outputs.md`). All of them consume the same YAML config and
produce the same events.

## Python facade

```python
from recognar import Recognar            # recognar.api.Recognar
from recognar.core.types import EventType

with Recognar.from_config("configs/scenarios/pet_finder.yaml") as app:
    app.on(EventType.ENROLLED_MATCH, lambda e: print("found", e.observation.label))
    app.on(EventType.UNKNOWN_PRESENT, lambda e: print("stranger", e.observation.gid))
    app.run(0)                            # camera index, video path or stream URL
```

| Member | Purpose |
|---|---|
| `Recognar(config, *, detector=None, resolver=None, pose_source=None, sinks=(), use_config_outputs=True)` | Build from a `RecognarConfig`. Defaults: YOLO detector, `build_resolver(config)`, sinks from `config.outputs`. |
| `Recognar.from_config(path_or_config, ...)` | Same, from a YAML path. |
| `on(event_type \| [types] \| None, callback)` / `off(callback)` | Subscribe / unsubscribe; callback exceptions are logged, never stop processing. |
| `queue(maxsize)` | A `QueueSink` to consume events from another thread. |
| `add_sink(sink)` | Any `OutputSink`. |
| `process(frame) -> list[IdentityEvent]` | Push one `Frame` (your own capture loop, e.g. a ROS callback). |
| `finish()` | End of a `process` stream: report visible identities as `lost`. |
| `run(source, *, max_frames=None, on_events=None)` | Consume a `FrameSource` / path / camera index until it ends. |
| `reset()` | New sequence: forget tracks and visibility (persistent stores are kept). |
| `stats`, `pipeline.profile()` | Counters and per-stage latency (`StageStats`: calls, mean / p50 / p95 / max ms). |
| `close()` / context manager | Flush sinks, close databases. |

Other entry points: `recognar.enroll.enroll_photos(config, gallery, embedders, label, cls,
photos)`, `recognar.resolver.builder.build_resolver / build_embedders`,
`recognar.sources.pose.open_pose_source(path, config)`,
`recognar.sources.realtime.LatestFrameSource(source, pace=False)`,
`recognar.export.export_timm / export_yolo`.

## Events

`IdentityEvent(type, observation, timestamp)`; serialised by
`recognar.core.events.event_to_dict` (JSON-friendly, used by every sink).

| `type` | When |
|---|---|
| `new_identity` | First sighting of an identity created in this run. |
| `reappeared` | A known identity visible again after `resolver.reappear_after_s`, or the first sighting in this run of an identity from the persistent store. |
| `updated` | Every other observation of a visible identity. |
| `lost` | A visible identity not observed for `resolver.lost_after_s`. |
| `enrolled_match` | Once per visit of an enrolled (named) identity. |
| `unknown_present` | Once per visit of a non-enrolled dynamic identity (a stranger). |
| `state_changed` | A semi-static landmark changed lifecycle state (`active` / `not_seen` / `gone`). |

`IdentityObservation` fields: `gid` (`per-` / `pet-` / `obj-` / `lmk-` + 26 hex), `cls`,
`domain`, `mobility`, `bbox_xyxy` (pixels), `confidence`, `timestamp`, `first_seen`,
`last_seen`, `camera_id`, `track_id`, `label`, `is_new`, `is_enrolled`, `world_position`
(metres in `spatial.frame_id`, static / semi-static only), `state`, `evidence`
(per-modality scores, `fused`; or `spatial`, `distance_m`).

## Configuration

One YAML file, validated by `recognar.core.config.RecognarConfig` (unknown keys are
errors; `recognar config-check FILE`). Sections:

| Section | Main keys |
|---|---|
| `detector` | `model`, `conf`, `iou`, `tracker`, `device`, `image_size` |
| `classes` / `default_policy` | per class: `mobility` (static / semi_static / dynamic), `domain`, `modalities`, `radius_m`, `min_observations`, `lifecycle` |
| `resolver` | `persistent`, `accept_threshold` / `reject_threshold` (shared decision scale), `confirm_frames`, `max_pending_frames`, `decide_on_loss`, `reverify_every_n_frames`, `max_embeddings_per_frame`, `lost_after_s`, `reappear_after_s`, `modality_weights`, `score_calibration`, ... |
| `embedders` | list of `{kind, options, calibration: {accept, reject}}`; kinds `face_onnx`, `body_onnx`, `pet_onnx`, `pet_timm`, `generic_hist` or `"module:callable"` |
| `gallery` | `path`, `encrypt`, `key_env`, `retention_days`, `max_prototypes_per_identity`, `min_quality` |
| `spatial` | `frame_id`, `depth_sources`, `max_range_m`, `camera_height_m`, `geo_origin`, `map_path` |
| `camera` | `intrinsics: {fx, fy, cx, cy, width, height}`, `mount: {translation, rpy_deg}` |
| `outputs` | list of `{type: jsonl \| mqtt \| websocket \| ros2 \| python, options, emit}` |

Every key is documented in `src/recognar/core/config.py` and `configs/default.yaml`.

## CLI

| Command | Purpose |
|---|---|
| `recognar config-check FILE` | Validate a config. |
| `recognar run --config C --source S [--pose P] [--output F] [--realtime] [--profile]` | Run the pipeline. `--pose`: TUM trajectory or GPS CSV. `--realtime`: process the newest frame, drop late ones. `--profile`: latency per stage. |
| `recognar enroll --config C --label NAME --class CLS PHOTO...` | Enrol a named identity from photos. |
| `recognar gallery --config C list \| delete GID... [--label L] \| purge [--days N]` | Access, erasure and retention (see `PRIVACY.md`). |
| `recognar weights list \| download NAME...` | Show / fetch model weights (`person`, `pet`, `all`, or single names); SHA-256 checked. The only command that downloads. |
| `recognar export timm --arch A --weights W --out F.onnx` | Backbone to ONNX, checked against PyTorch. |
| `recognar export yolo --model M --format onnx \| engine` | Detector export (TensorRT engines must be built on the target device). |

## Stability and versioning

* Versions follow semver; during 0.x minor versions may change the API. The single
  source of the version is `recognar.__version__` (the ROS 2 packages carry the same).
* **Frozen contracts**: the types in `recognar.core.types` and the protocols in
  `recognar.core.interfaces` change only with a minor version and a note in the changelog.
* **Databases**: the gallery has versioned, forward-only migrations
  (`recognar.gallery.schema.MIGRATIONS`, applied automatically on open, recorded in
  `schema_migrations`); the landmark map stores `schema_version` and refuses unknown
  versions. Opening a database written by a newer Recognar fails instead of corrupting it.
* **Embeddings are tied to their model**: every sample stores its `model` name and the
  gallery only compares samples of the same model. Changing a model (or its
  preprocessing, which is part of the name) needs re-enrolment; old samples are ignored,
  not mixed.
