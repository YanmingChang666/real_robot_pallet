"""RViz view of the front camera, plus keyboard control of the chassis.

Isaac Sim stays in charge of the scene. This launch only starts the ROS side:
the optical-frame transform, swerve_controller, RViz, and a teleop window.
The static transforms are the ROS optical frames (X right, Y down, Z along
the lens). That is the USD camera pose rolled 180 degrees about its X axis.
Do not run it together with navigation.launch.py. That launch also owns /cmd_vel.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("wheel_robot_nav")
    rviz_config = os.path.join(share, "config", "front_cam.rviz")
    use_rviz = LaunchConfiguration("use_rviz")
    use_teleop = LaunchConfiguration("use_teleop")

    optical = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="front_cam_optical_tf",
        arguments=[
            "--x", "0.33118",
            "--y", "0.00164",
            "--z", "0.15906",
            "--qx", "-0.5",
            "--qy", "0.5",
            "--qz", "-0.5",
            "--qw", "0.5",
            "--frame-id", "base_link",
            "--child-frame-id", "front_cam_optical",
        ],
    )
    d435 = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="d435_optical_tf",
        arguments=[
            "--x", "0.24464",
            "--y", "0.00164",
            "--z", "1.19771",
            "--qx", "-0.65328",
            "--qy", "0.65328",
            "--qz", "-0.27060",
            "--qw", "0.27060",
            "--frame-id", "base_link",
            "--child-frame-id", "d435_optical",
        ],
    )
    swerve = Node(
        package="wheel_robot_nav",
        executable="swerve_controller",
        parameters=[{"use_sim_time": False}],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": False}],
        condition=IfCondition(use_rviz),
    )
    teleop = ExecuteProcess(
        cmd=[
            "gnome-terminal",
            "--title=chassis teleop",
            "--",
            "bash",
            "-c",
            "ros2 run teleop_twist_keyboard teleop_twist_keyboard; exec bash",
        ],
        output="screen",
        condition=IfCondition(use_teleop),
    )
    keys = LogInfo(
        msg=(
            "Teleop window: i drives along +X, the camera look direction; "
            ", backs up; j and l turn; J and L strafe. "
            "RViz Image topics are /driver/camera/front_cam/image/Data and /driver/camera/d435/image/Data. "
            "The picture stays blank until wheel_robot_floor_tags.usda is playing."
        )
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("use_teleop", default_value="true"),
            keys,
            optical,
            d435,
            swerve,
            rviz,
            teleop,
        ]
    )
