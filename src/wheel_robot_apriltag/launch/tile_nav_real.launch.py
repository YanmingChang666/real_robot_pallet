"""Real-robot tile localization (+ optional navigation) for Linkhou chassis.

Does not start Isaac wheel_odometry or the sim-only eval node.

Typical:
  # RealSense already running at 1280x720, chassis driver up
  ros2 launch wheel_robot_apriltag tile_nav_real.launch.py
  ros2 launch wheel_robot_apriltag tile_nav_real.launch.py navigate:=true goals:="C2@0"

Requires Cyclone DDS to match Linkhou (see the vendor robot software interface doc):
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("map_path", default_value=""),
            DeclareLaunchArgument("flip_vertical", default_value="false"),
            DeclareLaunchArgument("init", default_value="tags"),
            # Empty d435_* disables the head camera subscription (NX often has none).
            # Optional local RealSense: d435_image:=/camera/camera/color/image_raw
            DeclareLaunchArgument("d435_image", default_value=""),
            DeclareLaunchArgument("d435_info", default_value=""),
            # Linkhou chassis front camera (no camera_info on many stacks → leave empty).
            DeclareLaunchArgument(
                "front_image", default_value="/driver/camera/camera_front/image/Data"
            ),
            DeclareLaunchArgument("front_info", default_value=""),
            DeclareLaunchArgument("odom_topic", default_value="/controller/odom"),
            DeclareLaunchArgument("navigate", default_value="false"),
            DeclareLaunchArgument("goals", default_value=""),
            DeclareLaunchArgument("serve", default_value="true"),
            DeclareLaunchArgument("bridge", default_value="true"),
            Node(
                package="wheel_robot_apriltag",
                executable="apriltag_tile_localize",
                output="screen",
                parameters=[
                    {
                        "map_path": ParameterValue(
                            LaunchConfiguration("map_path"), value_type=str
                        ),
                        "flip_vertical": ParameterValue(
                            LaunchConfiguration("flip_vertical"), value_type=bool
                        ),
                        "init": ParameterValue(
                            LaunchConfiguration("init"), value_type=str
                        ),
                        "d435_image": ParameterValue(
                            LaunchConfiguration("d435_image"), value_type=str
                        ),
                        "d435_info": ParameterValue(
                            LaunchConfiguration("d435_info"), value_type=str
                        ),
                        "front_image": ParameterValue(
                            LaunchConfiguration("front_image"), value_type=str
                        ),
                        "front_info": ParameterValue(
                            LaunchConfiguration("front_info"), value_type=str
                        ),
                        "odom_topic": ParameterValue(
                            LaunchConfiguration("odom_topic"), value_type=str
                        ),
                        "publish_odom_tf": True,
                    }
                ],
            ),
            Node(
                package="wheel_robot_nav",
                executable="linkhou_swerve_bridge",
                output="screen",
                condition=IfCondition(LaunchConfiguration("bridge")),
            ),
            Node(
                package="wheel_robot_apriltag",
                executable="apriltag_tile_navigate",
                output="screen",
                parameters=[
                    {
                        "map_path": ParameterValue(
                            LaunchConfiguration("map_path"), value_type=str
                        ),
                        "goals": ParameterValue(
                            LaunchConfiguration("goals"), value_type=str
                        ),
                        "serve": ParameterValue(
                            LaunchConfiguration("serve"), value_type=bool
                        ),
                    }
                ],
                condition=IfCondition(LaunchConfiguration("navigate")),
            ),
        ]
    )
