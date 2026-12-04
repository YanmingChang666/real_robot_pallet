from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    share = get_package_share_directory("wheel_robot_hw")
    default_params = os.path.join(share, "config", "eai_px_bridge.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("params_file", default_value=default_params),
            Node(
                package="wheel_robot_hw",
                executable="eai_px_bridge",
                name="eai_px_bridge",
                output="screen",
                parameters=[LaunchConfiguration("params_file")],
            ),
        ]
    )
