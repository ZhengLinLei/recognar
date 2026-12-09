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

## Example scenarios

| Scenario | Config |
|---|---|
| Robot guarding a server room: one authorised person, alert on anyone else | `configs/scenarios/server_room_guard.yaml` |
| Drone patrolling for fires: recognise already-known fires on the next pass | `configs/scenarios/fire_patrol_drone.yaml` |
| Find a specific pet among many dogs | `configs/scenarios/pet_finder.yaml` |
| Same traffic light, same id, every lap | `configs/scenarios/street_landmarks.yaml` |

## Status

E0–E3 are done: contracts, the end-to-end pipeline, every module (gallery, spatial map,
person / pet / generic embedders, outputs incl. MQTT, WebSocket and ROS 2, evaluation) and
the persistent identity resolver. On the synthetic long-term benchmark, identities are
recovered after absences and restarts with no false merges when appearance is reliable
(see `docs/modules/resolver.md`). Model weights are not shipped: real-world accuracy with
face / body / pet models is still to be measured. ROS 2 code has not been run on ROS yet.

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
