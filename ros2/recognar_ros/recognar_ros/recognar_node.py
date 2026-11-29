"""ROS 2 node: camera images (+ optional pose) in, Recognar identities out.

Subscribes:
    ~image (sensor_msgs/Image)              camera images (``image_topic``)
    ~camera_info (sensor_msgs/CameraInfo)   optional intrinsics (``camera_info_topic``)
    ~odom (nav_msgs/Odometry)               optional, ``pose_mode: odom`` or ``gps``
    ~fix (sensor_msgs/NavSatFix)            optional, ``pose_mode: gps``
    tf                                      ``pose_mode: tf`` (world_frame -> camera frame)

Publishes (through ``recognar.outputs.ros2.Ros2Sink``):
    recognar/events (recognar_msgs/IdentityEvent)
    recognar/identities (recognar_msgs/IdentityArray), one per processed frame

The camera frame must be the *optical* frame (z forward, x right, y down), which is the
convention Recognar's ``T_world_cam`` uses.

NOTE: written against the rclpy / tf2_ros APIs (Humble and later) but not run on a ROS 2
system yet; the conversion logic it relies on is unit-tested in the main repository.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, NavSatFix

from recognar.api import Recognar
from recognar.core.config import load_config
from recognar.core.types import CameraIntrinsics, Frame, Pose
from recognar.outputs import ros_convert as rc
from recognar.outputs.ros2 import Ros2Sink

POSE_MODES = ("none", "odom", "tf", "gps")


class LockedPoseBuffer:
    """Thread-safe ``PoseSource`` wrapper (pose callbacks run in parallel with images)."""

    def __init__(self, buffer: rc.PoseBuffer) -> None:
        self._buffer = buffer
        self._lock = threading.Lock()

    @property
    def frame_id(self) -> str:
        return self._buffer.frame_id

    def add_matrix(self, timestamp: float, T_world_cam: np.ndarray) -> None:
        with self._lock:
            self._buffer.add_matrix(timestamp, T_world_cam)

    def pose_at(self, timestamp: float) -> Pose | None:
        with self._lock:
            return self._buffer.pose_at(timestamp)


class RecognarNode(Node):
    def __init__(self) -> None:
        super().__init__("recognar")
        p = self.declare_parameter
        self.config_path = str(p("config", "").value)
        self.camera_id = str(p("camera_id", "cam0").value)
        image_topic = str(p("image_topic", "image").value)
        info_topic = str(p("camera_info_topic", "camera_info").value)
        self.pose_mode = str(p("pose_mode", "none").value)
        odom_topic = str(p("odom_topic", "odom").value)
        fix_topic = str(p("navsat_topic", "fix").value)
        self.world_frame = str(p("world_frame", "map").value)
        self.camera_frame = str(p("camera_frame", "").value)  # "" = image header frame
        self.pose_max_dt = float(p("pose_max_dt_s", 0.2).value)
        use_config_outputs = bool(p("use_config_outputs", False).value)

        if not self.config_path:
            raise ValueError("parameter 'config' (path to a Recognar YAML file) is required")
        if self.pose_mode not in POSE_MODES:
            raise ValueError(f"pose_mode must be one of {POSE_MODES}, got {self.pose_mode!r}")
        config = load_config(self.config_path)
        self._geo_origin = config.spatial.geo_origin
        if self.pose_mode == "gps" and self._geo_origin is None:
            raise ValueError("pose_mode 'gps' needs spatial.geo_origin in the config")

        self._intrinsics: CameraIntrinsics | None = None
        self._last_stamp: float | None = None
        self._T_base_cam: np.ndarray | None = None
        self._latest_odom_T: np.ndarray | None = None
        self._poses: LockedPoseBuffer | None = None
        if self.pose_mode != "none":
            self._poses = LockedPoseBuffer(
                rc.PoseBuffer(frame_id=self.world_frame, max_dt_s=self.pose_max_dt)
            )

        self._tf_buffer: Any = None
        if self.pose_mode in ("tf", "odom", "gps"):
            from tf2_ros import Buffer, TransformListener  # noqa: PLC0415

            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self)

        self.sink = Ros2Sink(node=self, frame_id=self.world_frame)
        self.recognar = Recognar(
            config,
            pose_source=self._poses,
            sinks=[self.sink],
            use_config_outputs=use_config_outputs,
        )

        image_group = MutuallyExclusiveCallbackGroup()
        aux_group = ReentrantCallbackGroup()
        self.create_subscription(
            Image,
            image_topic,
            self._on_image,
            qos_profile_sensor_data,
            callback_group=image_group,
        )
        if info_topic:
            self.create_subscription(
                CameraInfo,
                info_topic,
                self._on_camera_info,
                qos_profile_sensor_data,
                callback_group=aux_group,
            )
        if self.pose_mode in ("odom", "gps"):
            self.create_subscription(
                Odometry, odom_topic, self._on_odom, 50, callback_group=aux_group
            )
        if self.pose_mode == "gps":
            self.create_subscription(
                NavSatFix, fix_topic, self._on_fix, 10, callback_group=aux_group
            )
        self.get_logger().info(
            f"recognar node ready (image={image_topic}, pose_mode={self.pose_mode})"
        )

    # --- pose inputs ----------------------------------------------------------------

    def _base_to_camera(self, base_frame: str, camera_frame: str) -> np.ndarray | None:
        """Static base -> camera (optical) transform from tf, looked up once."""
        if self._T_base_cam is None and self._tf_buffer is not None and camera_frame:
            try:
                tf = self._tf_buffer.lookup_transform(base_frame, camera_frame, Time())
            except Exception as exc:  # tf2 raises several exception types
                self.get_logger().warn(
                    f"no tf {base_frame} -> {camera_frame} yet: {exc}",
                    throttle_duration_sec=5.0,
                )
                return None
            self._T_base_cam = rc.ros_transform_to_matrix(tf.transform)
        return self._T_base_cam

    def _on_odom(self, msg: Odometry) -> None:
        T_odom_base = rc.ros_pose_to_matrix(msg.pose.pose)
        self._latest_odom_T = T_odom_base
        if self.pose_mode != "odom" or self._poses is None:
            return
        T_base_cam = self._base_to_camera(msg.child_frame_id, self.camera_frame)
        if T_base_cam is not None:
            self._poses.add_matrix(
                rc.msg_stamp_to_seconds(msg.header.stamp), T_odom_base @ T_base_cam
            )

    def _on_fix(self, msg: NavSatFix) -> None:
        origin = self._geo_origin
        if self._poses is None or origin is None or msg.status.status < 0:  # no fix
            return
        enu = rc.geodetic_to_enu(
            msg.latitude,
            msg.longitude,
            msg.altitude,
            origin.latitude,
            origin.longitude,
            origin.altitude,
        )
        T_world_base = np.eye(4)
        if self._latest_odom_T is not None:  # orientation from odometry, position from GPS
            T_world_base[:3, :3] = self._latest_odom_T[:3, :3]
        T_world_base[:3, 3] = enu
        T_base_cam = self._T_base_cam if self._T_base_cam is not None else np.eye(4)
        self._poses.add_matrix(rc.msg_stamp_to_seconds(msg.header.stamp), T_world_base @ T_base_cam)

    def _tf_pose(self, camera_frame: str, stamp: Any, t: float) -> None:
        if self._poses is None or self._tf_buffer is None:
            return
        try:
            when = Time.from_msg(stamp)
            tf = self._tf_buffer.lookup_transform(self.world_frame, camera_frame, when)
        except Exception as exc:
            self.get_logger().warn(
                f"no tf {self.world_frame} -> {camera_frame}: {exc}", throttle_duration_sec=5.0
            )
            return
        self._poses.add_matrix(t, rc.ros_transform_to_matrix(tf.transform))

    # --- images ----------------------------------------------------------------------

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0 and msg.k[0] > 0:
            self._intrinsics = rc.camera_info_to_intrinsics(list(msg.k), msg.width, msg.height)

    def _to_bgr(self, msg: Image) -> np.ndarray:
        try:
            return rc.image_to_bgr(msg.data, msg.width, msg.height, msg.encoding, msg.step)
        except ValueError:
            from cv_bridge import CvBridge  # noqa: PLC0415  (fallback for other encodings)

            return np.ascontiguousarray(CvBridge().imgmsg_to_cv2(msg, "bgr8"))

    def _on_image(self, msg: Image) -> None:
        t = rc.msg_stamp_to_seconds(msg.header.stamp)
        if self._last_stamp is not None and t <= self._last_stamp:
            return  # duplicate or out-of-order frame: the pipeline requires increasing time
        self._last_stamp = t
        camera_frame = self.camera_frame or msg.header.frame_id
        if not self.camera_frame and camera_frame:
            self.camera_frame = camera_frame
        if self.pose_mode == "tf":
            self._tf_pose(camera_frame, msg.header.stamp, t)
        try:
            image = self._to_bgr(msg)
        except Exception as exc:
            self.get_logger().error(f"cannot decode image ({msg.encoding}): {exc}")
            return
        intr = self._intrinsics
        if intr is not None and (intr.width, intr.height) != (msg.width, msg.height):
            intr = None
        frame = Frame(image=image, timestamp=t, camera_id=self.camera_id, intrinsics=intr)
        events = self.recognar.process(frame)
        if not rc.visible_observations(events):
            # The sink only publishes an IdentityArray when something is visible; keep a
            # steady per-frame stream so consumers can tell "nothing seen" from "no data".
            self.sink.publish_identities([], t)

    def destroy_node(self) -> None:
        self.recognar.close()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = RecognarNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.recognar.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
