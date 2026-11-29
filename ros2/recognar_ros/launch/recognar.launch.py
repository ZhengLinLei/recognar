"""Launch the Recognar node.

    ros2 launch recognar_ros recognar.launch.py config:=/path/to/recognar.yaml \
        image_topic:=/camera/color/image_raw pose_mode:=tf
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("recognar_ros"))
    args = {
        "config": "",
        "params_file": str(share / "config" / "recognar_node.yaml"),
        "image_topic": "/camera/image_raw",
        "camera_info_topic": "/camera/camera_info",
        "pose_mode": "none",
        "world_frame": "map",
        "namespace": "",
    }
    declared = [DeclareLaunchArgument(name, default_value=value) for name, value in args.items()]
    node = Node(
        package="recognar_ros",
        executable="recognar_node",
        name="recognar",
        namespace=LaunchConfiguration("namespace"),
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "config": LaunchConfiguration("config"),
                "image_topic": LaunchConfiguration("image_topic"),
                "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                "pose_mode": LaunchConfiguration("pose_mode"),
                "world_frame": LaunchConfiguration("world_frame"),
            },
        ],
    )
    return LaunchDescription([*declared, node])
