# Scenario examples

Each example is a small, runnable robot application built on the `Recognar` facade: a config in `configs/scenarios/`, a script here, and a test in `tests/examples/`. Run them from the repository root as modules (`python -m examples.<name>`).

| Example | What it shows | Demo needs | Demo result (2026-12-09) |
|---|---|---|---|
| `server_room_guard` | One enrolled person is authorised; anyone else raises `UNKNOWN_PRESENT` | `recognar weights download person` + LFW | 10/10 visits of the operator recognised, 30/30 strangers alerted, 0 false alarms, 0 false accepts (each visit lasts 1.2 s: strangers who leave before the resolver is sure are reported when they leave, `decide_on_loss`) |
| `pet_finder` | "Jack" enrolled from photos, found among other dogs (`ENROLLED_MATCH`) | `recognar weights download pet` + DogFaceNet | 8 held-out dogs as Jack in turn: 65/88 visits of Jack found, 3/480 other dogs taken for Jack; with the DogFaceNet projection head (`--head`) 81/88 and 4/480 |
| `fire_patrol` | Semi-static fires from a GPS drone: same fire next day = same gid; new fires; extinguished fires become `not_seen` | nothing (synthetic) | 3/3 fires correct over two days with a restart; positions within 1 m |
| `street_landmarks` | Static landmarks with SLAM odometry: same traffic light = same gid every lap | nothing (synthetic) | 11/11 landmarks keep one gid over 3 laps with odometry drift and a restart; none merged (two lights 2.5 m apart) |

```bash
python -m examples.fire_patrol --demo
python -m examples.street_landmarks --demo
# Real models and datasets: download them first (nothing is fetched automatically).
recognar weights download person pet
python -m eval.datasets.download lfw --dest data/lfw --yes
python -m eval.datasets.download dogfacenet --dest data/dogfacenet --yes
python -m examples.server_room_guard --demo
python -m examples.pet_finder --demo
```

## Interactive window

Every example opens a window (`examples/viewer.py`) for its demo and for real runs:

* **camera view**: a box per identity: green with the name if enrolled, orange for
  unknown people / pets, blue / grey / red for landmarks that are active / not seen /
  gone, and a thin white `identifying...` box while Recognar is still deciding;
* **map** (fire patrol, street landmarks): every identity with a world position and the
  robot's trail, seen from above;
* **events**: the latest `new_identity`, `reappeared`, `enrolled_match`,
  `unknown_present`, `state_changed` and `lost` events.

`pet_finder` and `server_room_guard` also show the photo of who matters in a corner
("looking for Jack" / "authorised: Operator", green while they are in view) and a large
banner when it happens: "Jack found!", "Operator present", or a red "ALERT: unknown
person". On a camera or video, `--photo` does the same and enrols them from those photos
if nobody is enrolled under `--label` yet:

```bash
python -m examples.pet_finder --source 0 --label Jack --photo photos/jack_*.jpg
python -m examples.server_room_guard --source 0 --label Operator --photo photos/me_*.jpg
```

Keys: `space` pause / resume, `n` next frame while paused, `+` / `-` faster / slower,
`q` or `Esc` quit. `--paused` starts paused; `--no-window` keeps the text-only output
(as in the tests). The synthetic scenarios have no real images: their camera view shows
the scripted boxes on a grey background.

## Webcam: enrol strangers live (`webcam_enroll`)

```bash
recognar weights download person             # once: YOLO11n + YuNet + SFace
python -m examples.webcam_enroll              # webcam 0
```

Everyone in view gets a box: green with a name if enrolled, orange `[1]`…`[9] unknown` otherwise (`unknown (no face)` while no face sample exists yet). Press the number, type a name, press Enter: the person is enrolled from the face samples already collected (no photo is stored) and recognised by name from then on, also in later runs (gallery in `data/webcam.db`). `--auto` names every stranger `Person N`; `--no-window` prints events only. Checked on a clip of LFW faces: two strangers auto-enrolled, recognised by name when they came back and again in a second run; a person seen without a face was not enrolled. Enrol only people who agreed (`PRIVACY.md`); `recognar gallery --config data/webcam.yaml delete --label NAME` forgets them.

## On a real robot

```bash
# Enrol the people / pets that must be recognised by name (only embeddings are stored):
recognar enroll --config configs/scenarios/pet_finder.yaml --label Jack --class dog photos/jack_*.jpg

# Appearance scenarios: a camera index, video file or stream.
python -m examples.pet_finder --source 0 --label Jack
python -m examples.server_room_guard --source rtsp://camera/stream

# Spatial scenarios also need poses: a TUM trajectory (rtabmap: File > Export poses) or a
# GPS CSV (timestamp, lat, lon, alt, heading|yaw), plus camera.intrinsics / camera.mount
# in the config.
python -m examples.street_landmarks --source lap.mp4 --pose lap_poses.txt
python -m examples.fire_patrol --source patrol.mp4 --pose patrol_gps.csv
```

The same runs work without the scripts: `recognar run --config ... --source ... [--pose ...]` writes every event as JSONL (or to the outputs in the config: MQTT, WebSocket, ROS 2).

## How the demos are built (`sim.py`)

* **Spatial demos**: a `ScriptedDetector` projects objects at known world positions into
  the camera, using the *same* pose source the pipeline reads (the demo writes a real TUM
  or GPS CSV file first). Boxes get pixel noise, misses and false positives; the street
  demo also renders an RGB-D depth image. Fires use ground-plane / triangulated depth.
* **Appearance demos**: each "visit" is one dataset photo shown to the camera for a few
  frames as one track, with an empty frame after it. The models and the resolver are the
  real ones; only the detector is scripted (the photos are already crops).

Caveats: the appearance demos use dataset crops, not a robot camera (pose, light, size and blur will be worse in the field); DogFaceNet are dog *faces* while the pet scenario embeds whole bodies. The fire and street demos validate geometry, association and lifecycle, not a fire detector (none is shipped: train one on your data).
