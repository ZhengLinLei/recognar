# Outputs: sinks, client API and ROS 2

Identity events leave Recognar through `OutputSink`s (`core/interfaces.py`):
`publish(events)` is called once per frame with that frame's events, `close()` at shutdown.
Sinks are built from `config.outputs` by `outputs/registry.py`; each entry is

```yaml
outputs:
  - type: mqtt            # jsonl | python | mqtt | websocket | ros2
    options: {...}        # keyword arguments of the sink constructor / factory
    emit: [lost]          # optional event-type filter; empty = all
```

Optional libraries are imported lazily: importing the registry (or `recognar.api`) never
imports paho, websockets or rclpy. Building a sink whose library is missing raises an
`ImportError` naming the extra to install.

| type | class | extra |
|---|---|---|
| `jsonl` | `outputs.jsonl.JsonlSink` | — |
| `python` | `outputs.python_api.QueueSink` / `CallbackSink` | — |
| `mqtt` | `outputs.mqtt.MqttSink` | `recognar[mqtt]` (paho-mqtt ≥ 2) |
| `websocket` | `outputs.websocket.WebSocketSink` | `recognar[websocket]` (websockets ≥ 13) |
| `ros2` | `outputs.ros2.Ros2Sink` | ROS 2 + `recognar_msgs` (not on PyPI) |

## JSON event schema

Every network sink and the JSONL sink serialise events with `core.events.event_to_dict`:

```json
{
  "type": "new_identity",
  "timestamp": 12.4,
  "observation": {
    "gid": "per-0190c3...", "cls": "person", "domain": "person", "mobility": "dynamic",
    "bbox_xyxy": [100.0, 50.0, 200.0, 400.0], "confidence": 0.82,
    "timestamp": 12.4, "first_seen": 12.4, "last_seen": 12.4,
    "camera_id": "cam0", "track_id": 3, "label": null,
    "is_new": true, "is_enrolled": false,
    "world_position": [1.2, 0.4, 0.0], "state": null,
    "evidence": {"face": 0.71}
  }
}
```

Times are seconds on the robot clock, boxes are pixels, positions metres in the pose
frame. `type` is one of `new_identity`, `reappeared`, `updated`, `lost`,
`enrolled_match`, `unknown_present`, `state_changed` (see `docs/ARCHITECTURE.md`).
`world_position`, `label`, `track_id` and `state` may be `null`.

## Python client API (`recognar.api.Recognar`)

```python
from recognar.api import Recognar
from recognar.core.types import EventType

with Recognar.from_config("configs/default.yaml", detector=..., resolver=...) as rec:
    rec.on(EventType.NEW_IDENTITY, lambda ev: print(ev.observation.gid))
    q = rec.queue(maxsize=500)        # consume from another thread / asyncio
    rec.run("0")                      # camera index, video path, URL or FrameSource
    # or from your own loop:
    events = rec.process(frame)       # returns and delivers the frame's events
    rec.finish()                      # report remaining visible identities as LOST
```

* `from_config(path | RecognarConfig, detector=None, resolver=None, pose_source=None,
  sinks=(), use_config_outputs=True)`. Defaults: YOLO detector (`recognar[detect]`) and
  the current default resolver (`TrackIdResolver` until E3); any `IdentityResolver` can
  be injected.
* `on(type | [types] | None, cb)` / `off(cb)`: callbacks; exceptions are logged, never
  propagated. `queue()`, `add_sink()`, `sinks`, `stats`, `reset()`, `close()`.

### `CallbackSink`

`CallbackSink(callback=None, types=None)`, `.on(types, cb)`, `.remove(cb)`. Exceptions in
a callback are logged with traceback and counted in `.errors`. From config:
`{type: python, options: {mode: callback, callback: "my_pkg.handlers:on_event"}}`.

### `QueueSink`

`QueueSink(maxsize=1000)`: bounded, thread-safe, **drop-oldest** when full
(`.dropped` counts discarded events). `get(timeout)` (raises `TimeoutError`, or
`QueueClosed` after `close()` once empty), `get_nowait()`, `drain()`, blocking iteration
until closed, and `await get_async()` for asyncio. From config:
`{type: python, options: {maxsize: 1000}}`, then find it in `Recognar.sinks`.

## MQTT (`MqttSink`)

| option | default | meaning |
|---|---|---|
| `host`, `port`, `keepalive` | `localhost`, `1883`, `60` | broker |
| `topic` | `recognar/{camera_id}/{type}` | event topic template; fields `camera_id`, `type`, `gid`, `cls`, `domain`, `mobility` (`+ # /` in values become `_`) |
| `qos` | `0` | 0, 1 or 2 |
| `retain` | `false` | `true`, `false` or a list of event types to retain |
| `state_topic` | `recognar/{camera_id}/identities/{gid}` | retained "current state" per identity; `null` disables |
| `client_id`, `username`, `password_env` | — | credentials; the password is read from the named env variable |
| `tls`, `transport` | `false`, `tcp` | TLS with system CAs; `tcp` or `websockets` |
| `reconnect_min_s`, `reconnect_max_s` | `1`, `30` | reconnect back-off |

The state payload is `{"visible": bool, "timestamp", "last_event", "observation"}`;
`visible` turns false on `lost`. `clear_state(event)` deletes the retained message (use it
after erasing an identity). Publishing is non-blocking: paho's network thread sends,
reconnects automatically and queues QoS ≥ 1 messages while offline; QoS 0 messages
published while disconnected are dropped and counted in `.failed`.

## WebSocket (`WebSocketSink`)

`WebSocketSink(host="127.0.0.1", port=8765, snapshot=True)`. A server runs on a background
thread with its own asyncio loop; each event is broadcast as one JSON text message to all
clients (slow clients are skipped, never awaited). New clients first receive
`{"type": "snapshot", "identities": [<last event of every visible identity>]}`. Clients are
receive-only. `port: 0` picks a free port (read `.port`). The default bind address is
loopback so data stays on the device; set `host: 0.0.0.0` deliberately to expose it.
`close()` stops the server and joins the thread.

## ROS 2

> Not run on a ROS 2 system yet (developed on macOS without ROS). Pure conversions and the
> sink logic (with fake node/messages) are unit-tested; the node and packages are not.

Packages under `ros2/` (build instructions in `ros2/README.md`):

* `recognar_msgs` (ament_cmake): messages below.
* `recognar_ros` (ament_python): `recognar_node` and `recognar.launch.py`.

### Messages

`Identity.msg` (mirror of `IdentityObservation`):

| field | type | notes |
|---|---|---|
| `gid`, `cls`, `domain`, `mobility`, `camera_id` | string | |
| `track_id` | int64 | `-1` = none |
| `label` | string | `""` = none |
| `confidence` | float32 | |
| `bbox_xyxy` | float32[4] | pixels |
| `stamp`, `first_seen`, `last_seen` | builtin_interfaces/Time | |
| `is_new`, `is_enrolled` | bool | |
| `has_world_position` | bool | |
| `world_position` | geometry_msgs/Point | in the containing header's `frame_id` |
| `state` | string | `active`/`not_seen`/`gone`, `""` for dynamic |
| `evidence_keys`, `evidence_values` | string[], float32[] | parallel arrays |

`IdentityArray.msg`: `std_msgs/Header header` + `Identity[] identities` (visible this frame).
`IdentityEvent.msg`: `std_msgs/Header header`, `string type` (constants `NEW_IDENTITY`...),
`Identity identity`.

### Topics

| topic | type | when |
|---|---|---|
| `recognar/events` | `recognar_msgs/IdentityEvent` | one per event |
| `recognar/identities` | `recognar_msgs/IdentityArray` | per frame (node: always, also empty; bare sink: only when something is visible) |

Relative names follow the node namespace. Publishers are reliable, keep-last 10.

### Node (`recognar_node`)

Subscribes to `image` (`sensor_msgs/Image`; bgr8/rgb8/bgra8/rgba8/mono8 decoded without
cv_bridge, other encodings via cv_bridge), `camera_info` (intrinsics), and depending on
`pose_mode`: tf (`world_frame -> camera optical frame` at the image stamp), `odom`
(`nav_msgs/Odometry` composed with the static base -> camera tf) or `fix`
(`sensor_msgs/NavSatFix` → ENU around `spatial.geo_origin`, orientation from odometry).
Out-of-order images are dropped (the pipeline needs increasing timestamps). Images run in
an exclusive callback group and poses in a reentrant one on a `MultiThreadedExecutor`.
Parameters: `ros2/recognar_ros/config/recognar_node.yaml`.

### Using the sink in an existing node

`Ros2Sink(node=self, events_topic=..., identities_topic=..., frame_id="map")`; without
`node` it calls `rclpy.init()` if needed and creates its own node. `publish_identities(obs,
t)` publishes an array explicitly. Conversion helpers (stamps, quaternions/4×4 poses, ENU,
image decoding, `Identity` field dicts, `PoseBuffer`) live in `outputs/ros_convert.py` and
need no ROS installation.
