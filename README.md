# Recognar

**Persistent identities on top of YOLO, for robots.**

YOLO says *"there is a dog"*. Its tracker says *"it is track 7"* — until the dog leaves the
frame. Recognar says *"it is Jack, last seen yesterday in corridor B"*.

Recognar sits between the detector and your robot software and gives every physical
object a **global id (`gid`)** that survives occlusions, long absences and restarts:

- **Static objects** (traffic lights, doors, racks) are identified by their **position in the
  world**, using the robot's pose (wheel odometry, rtabmap, GPS).
- **Semi-static objects** (fires, parked cars) also have a **lifecycle**: active, not seen, gone.
- **Dynamic objects** (people, pets) are identified by **appearance re-identification**
  against a persistent gallery: face + clothing for people, body + face for pets.

Your software receives events such as `new_identity`, `reappeared`, `enrolled_match` or
`unknown_present` and decides how to react.

## Quick start

```bash
make install
# Enrol someone who must be recognised by name (only embeddings are stored):
recognar enroll --config configs/scenarios/pet_finder.yaml --label Jack --class dog photos/*.jpg
# Run on a camera / video; events go to JSONL (or MQTT, WebSocket, ROS 2 per the config):
recognar run --config configs/scenarios/pet_finder.yaml --source 0 --output -
# Static / semi-static classes also need the robot's poses:
recognar run --config configs/scenarios/street_landmarks.yaml --source lap.mp4 --pose poses.txt
```

## Example scenarios

Runnable examples with demos and measured results: [`examples/`](examples/README.md).

| Scenario | Config | Example |
|---|---|---|
| Robot guarding a server room: one authorised person, alert on anyone else | `configs/scenarios/server_room_guard.yaml` | `python -m examples.server_room_guard` |
| Drone patrolling for fires: recognise already-known fires on the next pass | `configs/scenarios/fire_patrol_drone.yaml` | `python -m examples.fire_patrol` |
| Find a specific pet among many dogs | `configs/scenarios/pet_finder.yaml` | `python -m examples.pet_finder` |
| Same traffic light, same id, every lap | `configs/scenarios/street_landmarks.yaml` | `python -m examples.street_landmarks` |

## Status

Version 0.1.0. E0–E5 are done: contracts, the end-to-end pipeline, every module (gallery,
spatial map, person / pet / generic embedders, outputs incl. MQTT, WebSocket and ROS 2,
evaluation), the persistent identity resolver with per-model score calibration, the four
scenarios with runnable demos, and edge / hardening work (per-stage profiling, real-time
frame dropping, embedding budget, ONNX export, retention, access and erasure commands).
Measured with real models on public datasets: faces (YuNet + SFace, LFW 98.9 %), dogs
(DINOv2, DogFaceNet rank-1 88 %); see `examples/README.md` for the scenario results.

Not done yet (see [`ROADMAP.md`](ROADMAP.md)): field tests on a robot camera, measurements
on a Jetson, a body / clothing re-ID model, a fire detector, running the ROS 2 node on ROS.

## Documentation

* [`docs/API.md`](docs/API.md): Python facade, events, configuration, CLI, versioning.
* [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md): profiling, real-time operation, model export, Jetson.
* [`PRIVACY.md`](PRIVACY.md): what is stored, encryption, retention, access and erasure.
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/modules/`](docs/modules/): internals.
* [`examples/`](examples/README.md): the four scenarios.

## Development

```bash
make install                      # dev tools + OpenCV
.venv/bin/pip install -e '.[detect]'   # ultralytics YOLO, for `recognar run`
make check
.venv/bin/recognar run --source video.mp4 --config configs/default.yaml --output -
.venv/bin/recognar config-check configs/scenarios/server_room_guard.yaml
```


> [!NOTE]  
> Project made with the help of AI to accelerate project creation.

## License

Recognar is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).

Model weights and datasets are not part of this repository and keep their own licences,
some of them non-commercial (e.g. InsightFace weights, Market-1501, LFW). The module docs
list the licence of every model and dataset referenced.
