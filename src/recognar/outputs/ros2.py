"""ROS 2 sink: publishes ``recognar_msgs`` messages from an rclpy node.

Needs a sourced ROS 2 environment (``rclpy``) and the ``recognar_msgs`` interface package
built from ``ros2/recognar_msgs`` with colcon. Both are imported lazily, so this module
is importable everywhere; the field conversion lives in ``outputs.ros_convert``.

Topics (relative names, so they follow the node's namespace):

* ``events_topic`` (``recognar/events``): one ``recognar_msgs/IdentityEvent`` per event.
* ``identities_topic`` (``recognar/identities``): one ``recognar_msgs/IdentityArray`` per
  published batch (= per frame in the pipeline) with the identities visible in it.

Not tested on a ROS 2 system: see ``docs/modules/outputs.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from recognar.core.types import IdentityEvent, IdentityObservation
from recognar.outputs.ros_convert import (
    apply_fields,
    event_to_fields,
    identity_array_fields,
    observation_to_fields,
    visible_observations,
)

_ROS_HINT = (
    "source a ROS 2 installation and build ros2/recognar_msgs with colcon "
    "(see ros2/README.md); rclpy is not available on PyPI"
)


def _import_ros() -> tuple[Any, Any]:
    try:
        import rclpy  # noqa: PLC0415  (only available in a ROS 2 environment)
        from recognar_msgs import msg  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            f"the 'ros2' output sink needs rclpy and recognar_msgs: {_ROS_HINT}"
        ) from exc
    return rclpy, msg


class Ros2Sink:
    """Publishes identity events on ROS 2 topics.

    Args:
        node: an existing ``rclpy.node.Node`` to create publishers on. When None, the
            sink calls ``rclpy.init()`` if needed and creates its own node named
            ``node_name`` (publishing needs no spinning).
        frame_id: ``header.frame_id`` of the messages, i.e. the frame of
            ``world_position`` (usually the pose source frame, e.g. ``map``).
        qos_depth: history depth of the publishers (reliable, keep-last).
    """

    def __init__(
        self,
        node: Any | None = None,
        events_topic: str = "recognar/events",
        identities_topic: str = "recognar/identities",
        frame_id: str = "map",
        qos_depth: int = 10,
        node_name: str = "recognar_sink",
        msg_module: Any | None = None,
    ) -> None:
        if node is None or msg_module is None:
            rclpy, msg = _import_ros()
            msg_module = msg_module or msg
            if node is None:
                if not rclpy.ok():
                    rclpy.init()
                node = rclpy.create_node(node_name)
                self._owns_node = True
            else:
                self._owns_node = False
        else:
            self._owns_node = False
        self.node = node
        self.frame_id = frame_id
        self._msg = msg_module
        self._events_pub = node.create_publisher(msg_module.IdentityEvent, events_topic, qos_depth)
        self._array_pub = node.create_publisher(
            msg_module.IdentityArray, identities_topic, qos_depth
        )
        self._closed = False

    def _identity_msg(self, obs: IdentityObservation) -> Any:
        return apply_fields(self._msg.Identity(), observation_to_fields(obs))

    def event_msg(self, event: IdentityEvent) -> Any:
        """Build a ``recognar_msgs/IdentityEvent`` for ``event``."""
        fields = event_to_fields(event, self.frame_id)
        identity = fields.pop("identity")
        msg = apply_fields(self._msg.IdentityEvent(), fields)
        msg.identity = apply_fields(self._msg.Identity(), identity)
        return msg

    def array_msg(self, observations: Sequence[IdentityObservation], timestamp: float) -> Any:
        """Build a ``recognar_msgs/IdentityArray``."""
        fields = identity_array_fields([], timestamp, self.frame_id)
        fields.pop("identities")
        msg = apply_fields(self._msg.IdentityArray(), fields)
        msg.identities = [self._identity_msg(o) for o in observations]
        return msg

    def publish_identities(
        self, observations: Sequence[IdentityObservation], timestamp: float
    ) -> None:
        """Publish an ``IdentityArray`` explicitly (e.g. an empty one for a frame
        without identities, which ``publish`` never sees)."""
        if not self._closed:
            self._array_pub.publish(self.array_msg(observations, timestamp))

    def publish(self, events: Sequence[IdentityEvent]) -> None:
        if self._closed or not events:
            return
        for ev in events:
            self._events_pub.publish(self.event_msg(ev))
        visible = visible_observations(events)
        if visible:
            self.publish_identities(visible, max(ev.timestamp for ev in events))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.node.destroy_publisher(self._events_pub)
        self.node.destroy_publisher(self._array_pub)
        if self._owns_node:
            self.node.destroy_node()
