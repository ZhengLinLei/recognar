# Spatial identity (`recognar.spatial`, `recognar.sources.pose_*`)

Owner: WP-B. Static objects (traffic lights, racks, doors) get their identity from their
position in the world. Semi-static ones (fires, parked cars) also have a lifecycle
(`ACTIVE -> NOT_SEEN -> GONE`). Pure numpy + stdlib `sqlite3`: no extra dependencies.

```
Detection + Frame + Pose
   │  geometry.SpatialProjector      2D -> 3D point + 3x3 covariance
   ▼
associator.SpatialAssociator         optimal assignment to landmarks; delayed creation
   │                                 through candidates (min_observations)
   ▼
landmark_map.SqliteLandmarkMap       persistent LandmarkMap (SQLite), fusion, anchors
   │
lifecycle.LandmarkLifecycle          semi-static state machine -> StateTransition
```

`engine.SpatialEngine` wires the four together: `process(frame, pose, detections)` returns
per-detection `ProjectedPoint`s and `SpatialAssignment`s plus the frame's lifecycle
`StateTransition`s. This is what the resolver (E3) is expected to call.

## Frame conventions

* **Camera**: OpenCV optical frame: `+z` forward, `+x` right, `+y` down.
* **World**: the pose source frame (`Pose.frame_id`), assumed **z-up** (ROS `map`/`odom`,
  local ENU for GPS). `p_world = T_world_cam @ p_cam`.
* `geometry.look_at(position, target)` builds a `T_world_cam` for tests/simulations;
  `sources.pose_list.optical_extrinsic(t, rpy)` builds `T_base_cam` for a camera on a
  ROS body (x forward, y left, z up).

## Projection (`geometry.py`)

Methods are tried in `SpatialConfig.depth_sources` order; the first that succeeds wins.

| Method | Point | Fails when | Covariance |
|---|---|---|---|
| `sensor` | bbox centre at the median depth of the central 50 % of the box (or the mask), ignoring 0/NaN | no depth / intrinsics, < 10 % valid pixels, out of range | along ray: `0.02 + 0.003 z²` (+ spread); across: `range · σ_px / f` |
| `triangulation` | weighted least-squares intersection of bearing rays to the bbox centre from several views of the same track (`TriangulationAccumulator`, per `(camera_id, track_id)`) | < 2 views, parallax < 3°, point behind a camera | `inv(Σ wᵢ (I - dᵢdᵢᵀ))`, wᵢ = 1/(σ_bearing·rangeᵢ)², inflated by the residual χ²/dof |
| `ground_plane` | bbox bottom-centre ray ∩ horizontal ground plane | ray above / flatter than `ground_min_depression_deg` (5°) below the horizon, no usable height | along: `r/tan(dep)·σ_pitch ⊕ r/h·σ_h`; across: `range · σ_px / f`; vertical: +0.5 m (foot vs centre) |

All methods add the pose position covariance (`Pose.covariance[:3,:3]`) or, when the pose
has none, `default_pose_sigma_m` (0.2 m) isotropic, which models localisation
repeatability between visits.

Ground plane height (`ProjectionSettings.ground_height_mode`): `pose` = plane `z = 0`
(camera height = pose z); `config` = plane `SpatialConfig.camera_height_m` below the
camera (2D odometry, GPS altitude); `auto` (default) = `pose` if the pose z ≥ 5 cm,
else `config`. Assumes flat, horizontal ground near the object and that the object's
bottom edge touches it (fires, racks, doors: yes; traffic lights on a hidden pole: no).

## Landmark map (`landmark_map.py`)

`SqliteLandmarkMap(config: SpatialConfig, radius_m: {cls: R}, *, path=None,
intrinsics=None, settings=LandmarkMapSettings())`. `radii_from_policies(policies)`
builds `radius_m` from `ClassPolicy`s. `path=":memory:"` for a throw-away map. In-memory
copy + write-through SQLite (WAL); thread-safe.

* **Gate** (`gate()`), per class:
  * no covariances: Euclidean `d ≤ R`;
  * with covariances (`S = P_landmark + R_obs`): Mahalanobis `d_M ≤ 4` (or `d ≤ 0.5 R`,
    a guard against over-confident covariances). The radius may grow with the uncertainty
    along the offset (`4σ`), capped at `2R`; beyond `R` a match also needs `d_M ≤ 2.5`.
* **Ranking / cost**: `-log(score)`, `score = exp(-d_M²/2)` (or `1 - d/R`).
* **Fusion**: information filter `P' = (P⁻¹+R⁻¹)⁻¹`, `x' = P'(P⁻¹x + R⁻¹z)`; eigenvalues
  floored at `min_sigma_m²` (0.1 m) so drift cannot make a landmark un-associable.
* `in_view(pose, max_range_m, *, intrinsics=None)`: range, plus image bounds minus a 5 %
  margin and depth ≥ 0.3 m if intrinsics are known (argument or constructor default).
* **Anchors / loop closure**: `upsert(..., anchor=pose.anchor, anchor_pose=T_world_node)`
  or `register_anchor(node, T)` stores each pose-graph node's pose. `reanchor({node:
  Pose})` applies `T_new @ inv(T_old)` to the position and covariance of each landmark
  anchored to that node, then stores the new node pose. Anchors with no previous pose are
  only registered.
* `upsert` never changes the lifecycle state (the lifecycle owns it via `set_state`).
* Extras: `candidates`, `within_radius`, `landmarks(cls, states)`, `state_since`,
  `set_label`, `close` / context manager.

## Associator (`associator.py`)

`SpatialAssociator(map, policies, settings=None, default_policy=None).update(detections,
points, timestamp, pose=None, anchor_pose=None) -> [SpatialAssignment | None]`.

1. Detections of a class are assigned to landmarks with the Hungarian algorithm
   (`assignment.linear_assignment`, numpy-only): two detections in a frame never share a
   landmark.
2. Unmatched detections feed in-memory *candidates* (again by optimal assignment). A
   candidate becomes a landmark after `ClassPolicy.min_observations` observations from
   distinct frames (all its observations are fused in); it expires after
   `candidate_ttl_s` (10 s). A single false detection never creates a landmark.
3. On promotion, if a landmark of the class lies within `R` of the candidate and was not
   seen *in the same frame* as the candidate, the candidate is folded into it instead of
   creating a duplicate. Two objects seen simultaneously within `R` become two landmarks.

`SpatialAssignment.gid is None` (`pending`) means the detection only fed candidate
`candidate_id`; the resolver should not emit an identity yet.

## Lifecycle (`lifecycle.py`)

`LandmarkLifecycle(map, policies, settings).update(pose, timestamp, detected_gids,
intrinsics=None) -> [StateTransition]`. Only classes with
`ClassPolicy.effective_lifecycle()` (semi-static) are handled.

* In view and undetected: accumulate time between consecutive updates (steps longer than
  `max_step_s` = 2 s are a discontinuity and credit nothing, so being away does not count).
  At `not_seen_after_s` -> `NOT_SEEN`.
* `NOT_SEEN` for `gone_after_s` (robot clock, in view or not) -> `GONE`. After a restart,
  the timeout resumes from the persisted `state_since`.
* Detected while `NOT_SEEN` / `GONE` -> `ACTIVE`.

`transition_event(tr, domain, camera_id)` builds the `STATE_CHANGED` `IdentityEvent`
(zero bbox, `state = new`, `evidence = {"from_<old>": 1.0}`) for `ResolverResult.events`.

## Pose sources (`sources/pose_*.py`)

All implement `PoseSource` on top of `pose_list.ListPoseSource`: linear translation +
SLERP rotation; `None` before/after the stored range (± `tolerance_s`) or across gaps
> `max_gap_s`; `add(pose)` for streaming (thread-safe, out-of-order ok, `max_size`);
optional `T_base_cam` applied *after* interpolation; anchor/covariance from the nearest
sample.

* `pose_trajectory.TrajectoryPoseSource(path, frame_id, T_base_cam=...)`: TUM files
  (`t tx ty tz qx qy qz qw`, `#` comments). rtabmap exports `base_link` poses (pass
  `optical_extrinsic(...)`); most visual SLAM tools export optical camera poses (no
  extrinsic). `write_tum` for export/tests.
* `pose_gps.GpsPoseSource(path, origin: GeoOrigin | None, T_body_cam=...)`: CSV with
  `timestamp, lat, lon[, alt], heading|yaw[, pitch, roll]` (degrees by default; heading
  clockwise from north, yaw counter-clockwise from east). WGS84 -> ECEF -> ENU implemented
  in `EnuConverter` (with the inverse, e.g. to report a fire in lat/lon). Use a fixed
  `SpatialConfig.geo_origin` so the map stays valid across days (else the first fix).

## Configuration

Uses `SpatialConfig` (`depth_sources`, `max_range_m`, `camera_height_m`, `frame_id`,
`map_path`, `geo_origin`) and `ClassPolicy` (`radius_m`, `min_observations`,
`lifecycle`). Module-local frozen settings (to be wired by the integrator):
`ProjectionSettings`, `LandmarkMapSettings`, `AssociatorSettings`, `LifecycleSettings`,
`GpsCsvSettings`. Defaults are tuned with the synthetic scenes below.

## Validation (synthetic, `tests/unit/spatial/test_spatial_simulation.py`)

~41 landmarks (racks R=1 m, traffic lights R=1.5 m, plus pairs 2.1 R apart), 3 patrols of
a 40 m loop, map closed/reopened before patrol 3; per-frame pose noise (3 cm, 0.3°) and a
per-patrol bias (σ 0.2 m, 0.3°), 1.5 px box noise, stereo-like depth noise, 10 % misses,
5 % single-frame false positives, depth occlusion. Seeds 0-10:

| Scene | Revisit gid consistency | Merges (> 2R) | Ghost landmarks |
|---|---|---|---|
| RGB-D ground robot (sensor depth) | 98.3-100 % (mean 99.7 %) | 0 | 0 |
| Drone, ground plane only | 99.9-100 % | 0 | 0 |

## Limitations

* No occlusion model in `in_view`: a hidden semi-static landmark accumulates unseen time.
* Sensor depth uses a box region; heavily overlapping boxes need masks for clean depth.
* Ground plane assumes flat horizontal ground and objects standing on it; mixing ground-
  plane points (foot) and depth points (centre) relies on the loose vertical covariance.
* Objects of the same class closer than `R` are only separated when seen in the same frame.
* Without a pose covariance, revisit drift beyond ~2-3 × `default_pose_sigma_m` can split
  a landmark; set it from the localisation system's repeatability.
* Linear scan per class: fine up to ~10⁴ landmarks; add a spatial index beyond that.
