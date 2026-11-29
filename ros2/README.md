# Recognar ROS 2 packages

> **Status: not yet run on a ROS 2 system.** The packages were written against the
> ROS 2 Humble+ APIs (rclpy, tf2_ros, ament) but have not been built with colcon or
> executed. The conversion logic they use (`recognar.outputs.ros_convert`) and the
> publishing sink (`recognar.outputs.ros2.Ros2Sink`, with fake node/messages) are
> unit-tested in the main repository. Expect small fixes on first build.

| Package | Type | Content |
|---|---|---|
| `recognar_msgs` | ament_cmake | `Identity.msg`, `IdentityArray.msg`, `IdentityEvent.msg` |
| `recognar_ros` | ament_python | `recognar_node` + `recognar.launch.py` |

## Build

```bash
source /opt/ros/humble/setup.bash
# The recognar Python package is not a ROS package: install it into the Python
# interpreter ROS uses (system python3 or a venv created with --system-site-packages).
pip install -e '/path/to/recognar[detect]'

mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
ln -s /path/to/recognar/ros2/recognar_msgs .
ln -s /path/to/recognar/ros2/recognar_ros .
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 launch recognar_ros recognar.launch.py \
    config:=/path/to/recognar/configs/default.yaml \
    image_topic:=/camera/color/image_raw \
    camera_info_topic:=/camera/color/camera_info \
    pose_mode:=tf world_frame:=map

ros2 topic echo /recognar/events
ros2 topic echo /recognar/identities
```

`pose_mode`:

* `none` — no pose; static/semi-static classes cannot be anchored in the world.
* `tf` — `world_frame -> camera optical frame` looked up at each image stamp
  (e.g. rtabmap publishing `map -> odom -> base_link -> camera_optical`).
* `odom` — `nav_msgs/Odometry` pose composed with the static
  `base -> camera optical` transform from tf.
* `gps` — position from `sensor_msgs/NavSatFix` converted to ENU around
  `spatial.geo_origin` of the config, orientation from the latest odometry.

All parameters are listed in `recognar_ros/config/recognar_node.yaml`. The camera frame
must be the **optical** frame (z forward, x right, y down).

## Using the sink from your own node

```python
from recognar.api import Recognar
from recognar.outputs.ros2 import Ros2Sink

sink = Ros2Sink(node=self, frame_id="map")  # publishers on your node
rec = Recognar.from_config(path, sinks=[sink], use_config_outputs=False)
events = rec.process(frame)  # also returned to you
```

Interface details: `docs/modules/outputs.md`.
