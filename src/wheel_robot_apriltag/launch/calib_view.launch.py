"""RViz for the head-D435 calibration (tools/calibrate_d435.sh watch / calibrate).

Frames (the calibration node publishes all but the robot links)
    calib -> base_link                      chassis from the chassis camera's wall tags
             base_link -> camera_front      map pose (the reference camera)
             base_link -> ... -> waist_yaw_Link   robot_state_publisher, live waist joints
                                waist_yaw_Link -> d435_optical   the calibrated mount
    calib -> base_d435                      chassis as the D435 places it (should sit on base_link)
    calib -> tag_<id>                       calibration sheets (solved poses once calibrated)

Without ``urdf_path`` there is no robot model, and the node publishes
base_link -> d435_optical directly. The joint relay (/calib_view/joint_states) comes from the node,
which fills the joints nobody publishes (wheels) with 0, like tile_view_real.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context, *args, **kwargs):
    urdf_path = LaunchConfiguration("urdf_path").perform(context).strip()
    actions = []
    if urdf_path:
        with open(urdf_path) as handle:
            urdf = handle.read()
        actions.append(
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="calib_view_robot_state_publisher",
                output="log",
                parameters=[{"robot_description": urdf}],
                remappings=[("joint_states", "/calib_view/joint_states")],
            )
        )
    if LaunchConfiguration("rviz").perform(context).lower() == "true":
        rviz_config = LaunchConfiguration("rviz_config").perform(context).strip()
        if not rviz_config:
            from ament_index_python.packages import get_package_share_directory

            rviz_config = os.path.join(get_package_share_directory("wheel_robot_apriltag"), "config", "calib_watch.rviz")
        actions.append(
            Node(package="rviz2", executable="rviz2", name="calib_view_rviz", arguments=["-d", rviz_config], output="log")
        )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("urdf_path", default_value="", description="robot URDF; empty = no robot model"),
            DeclareLaunchArgument("rviz_config", default_value=""),
            DeclareLaunchArgument("rviz", default_value="true"),
            OpaqueFunction(function=_nodes),
        ]
    )
