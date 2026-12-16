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
            # /controller/odom x, y are right in the odom frame; its yaw is 0 and
            # the heading is in the chassis TF. A fixed -90 only fitted one start
            # heading (nav_miss bag: 1.98 m off after 1.5 m of driving).
            DeclareLaunchArgument("odom_axis_deg", default_value="0.0"),
            DeclareLaunchArgument("odom_yaw_from_tf", default_value="true"),
            # Head-D435 mount calibration (tools/calibrate_d435.sh) and lens calibrations.
            DeclareLaunchArgument("d435_calib", default_value=""),
            DeclareLaunchArgument("joint_states_topic", default_value="/joint_states"),
            DeclareLaunchArgument("front_camera_yaml", default_value=""),
            DeclareLaunchArgument("d435_camera_yaml", default_value=""),
            DeclareLaunchArgument("navigate", default_value="false"),
            DeclareLaunchArgument("goals", default_value=""),
            DeclareLaunchArgument("serve", default_value="true"),
            # Navigator: execute:=false = dry run (plan and draw, wheels still); dry_start:=pickup = no localization needed.
            DeclareLaunchArgument("execute", default_value="true"),
            DeclareLaunchArgument("dry_start", default_value=""),
            # Keep the wheels off the floor-tag sheets where possible.
            DeclareLaunchArgument("avoid_sheets", default_value="true"),
            # Drive: pull drift off a leg back while driving; corner tolerance (m).
            DeclareLaunchArgument("cross_track_gain", default_value="1.0"),
            DeclareLaunchArgument("leg_pos_tol", default_value="0.03"),
            # Smooth travel: blended tag + odometry pose, braking profile, no
            # cross-track sign flips. smooth_drive:=false = the old drive law.
            # travel_speed 0 = manual_max_linear (0.15 m/s).
            DeclareLaunchArgument("smooth_drive", default_value="true"),
            DeclareLaunchArgument("travel_speed", default_value="0.0"),
            # The swerve bridge writes SetMotorCmd and fights ManualMoveCmd.
            DeclareLaunchArgument("bridge", default_value="false"),
            DeclareLaunchArgument("manual_move", default_value="true"),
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
                        "odom_axis_deg": ParameterValue(
                            LaunchConfiguration("odom_axis_deg"), value_type=float
                        ),
                        "odom_yaw_from_tf": ParameterValue(
                            LaunchConfiguration("odom_yaw_from_tf"), value_type=bool
                        ),
                        # The chassis controller already publishes odom -> base_link.
                        # A second copy here flips the model between two yaws.
                        "publish_odom_tf": False,
                        "d435_calib": ParameterValue(LaunchConfiguration("d435_calib"), value_type=str),
                        "joint_states_topic": ParameterValue(LaunchConfiguration("joint_states_topic"), value_type=str),
                        "front_camera_yaml": ParameterValue(LaunchConfiguration("front_camera_yaml"), value_type=str),
                        "d435_camera_yaml": ParameterValue(LaunchConfiguration("d435_camera_yaml"), value_type=str),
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
                        "execute": ParameterValue(LaunchConfiguration("execute"), value_type=bool),
                        "dry_start": ParameterValue(LaunchConfiguration("dry_start"), value_type=str),
                        "avoid_sheets": ParameterValue(LaunchConfiguration("avoid_sheets"), value_type=bool),
                        "cross_track_gain": ParameterValue(LaunchConfiguration("cross_track_gain"), value_type=float),
                        "leg_pos_tol": ParameterValue(LaunchConfiguration("leg_pos_tol"), value_type=float),
                        "smooth_drive": ParameterValue(LaunchConfiguration("smooth_drive"), value_type=bool),
                        "travel_speed": ParameterValue(LaunchConfiguration("travel_speed"), value_type=float),
                        "serve": ParameterValue(
                            LaunchConfiguration("serve"), value_type=bool
                        ),
                        "manual_move": ParameterValue(
                            LaunchConfiguration("manual_move"), value_type=bool
                        ),
                    }
                ],
                condition=IfCondition(LaunchConfiguration("navigate")),
            ),
        ]
    )
