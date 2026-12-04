"""RViz for Linkhou real-robot front camera + lidar point clouds.

Point clouds use frame_id ``camera_front`` / lidar frames. If the robot does not
publish those TFs into ``base_link``, RViz MessageFilter queues fill and drop
messages. This launch can publish approximate static TFs (override with
``publish_static_tf:=false`` when the robot already provides them).

    source tools/ros_env_real.sh
    ros2 launch wheel_robot_nav sensor_view_real.launch.py
    ros2 launch wheel_robot_nav sensor_view_real.launch.py publish_static_tf:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("wheel_robot_nav")
    default_rviz = os.path.join(share, "config", "sensor_view_real.rviz")
    return LaunchDescription(
        [
            DeclareLaunchArgument("rviz_config", default_value=default_rviz),
            DeclareLaunchArgument(
                "publish_static_tf",
                default_value="true",
                description="Publish base_link -> camera_front / lidar_* if robot TF is missing",
            ),
            # Approximate mounts (metres). Tune to the real robot or replace with
            # steward/GetSensorsExtrinsic. Defaults match the sim front-cam slot.
            # Defaults from wheel_robot_floor_tags_1x1.json front_cam xyz + optical rpy.
            DeclareLaunchArgument("camera_xyz", default_value="0.331 0.002 0.159"),
            DeclareLaunchArgument("camera_rpy", default_value="-1.5707963 0 -1.5707963"),
            DeclareLaunchArgument("lidar_front_xyz", default_value="0.25 0.15 0.35"),
            DeclareLaunchArgument("lidar_front_rpy", default_value="0 0 0"),
            DeclareLaunchArgument("lidar_back_xyz", default_value="-0.25 -0.15 0.35"),
            DeclareLaunchArgument("lidar_back_rpy", default_value="0 0 3.14159"),
            # These create base_link in the TF tree (as parent). Alone, the robot
            # often has neither base_link nor camera_front — RViz Fixed Frame must
            # then be set to a frame that actually exists (see tools/list_tf_frames.py).
            #
            # Optical convention for depth clouds: Z forward, Y down → rpy = -π/2, 0, -π/2
            # relative to a body-fixed camera link. Here we publish body→optical in one hop.
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="tf_camera_front",
                arguments=[
                    "--x", "0.331",
                    "--y", "0.002",
                    "--z", "0.159",
                    "--roll", "-1.5707963",
                    "--pitch", "0",
                    "--yaw", "-1.5707963",
                    "--frame-id", "base_link",
                    "--child-frame-id", "camera_front",
                ],
                condition=IfCondition(LaunchConfiguration("publish_static_tf")),
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="tf_lidar_front",
                arguments=[
                    "--x", "0.25",
                    "--y", "0.15",
                    "--z", "0.35",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "base_link",
                    "--child-frame-id", "lidar_front",
                ],
                condition=IfCondition(LaunchConfiguration("publish_static_tf")),
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="tf_lidar_back",
                arguments=[
                    "--x", "-0.25",
                    "--y", "-0.15",
                    "--z", "0.35",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "3.14159",
                    "--frame-id", "base_link",
                    "--child-frame-id", "lidar_back",
                ],
                condition=IfCondition(LaunchConfiguration("publish_static_tf")),
            ),
            # Merged lidar cloud often uses frame_id "lidar" or similar; alias to base_link.
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="tf_lidar_merged",
                arguments=[
                    "--x", "0",
                    "--y", "0",
                    "--z", "0",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "base_link",
                    "--child-frame-id", "lidar",
                ],
                condition=IfCondition(LaunchConfiguration("publish_static_tf")),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="sensor_view_real_rviz",
                arguments=["-d", LaunchConfiguration("rviz_config")],
                output="screen",
            ),
        ]
    )
