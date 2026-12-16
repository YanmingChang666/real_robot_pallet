"""RViz view of the tile cell with the robot model and every frame.

Frames (all in RViz's TF tree, one time base: this machine's clock)
    world -> odom -> base_link -> (arm, wheels, tool0_L/R from the URDF)
                              -> d435_optical, front_cam_optical
    world -> pallet       (measured once a pallet tag is seen, else the map's)
    world -> pallet_map   (where the map puts the pallet)

``world -> odom`` and ``odom -> base_link`` come from apriltag_tile_localize
(tools/tile_nav.sh). Start that first, then this:

    ros2 launch wheel_robot_apriltag tile_view.launch.py
    ros2 launch wheel_robot_apriltag tile_view.launch.py robot_model:=false   # with MoveIt running

With MoveIt (``isaac_moveit.launch.py base_tf:=none``) its own
robot_state_publisher draws the arm, so set ``robot_model:=false`` here; two
would publish every arm link twice.

RViz's "2D Goal Pose" tool sends a goal to the navigator (/apriltag/goto).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("wheel_robot_apriltag")
    urdf_path = os.path.join(get_package_share_directory("wheel_robot_moveit_config"), "config", "wheel_robot.urdf")
    with open(urdf_path) as handle:
        urdf = handle.read()
    robot_model = LaunchConfiguration("robot_model")
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_model", default_value="true",
                                  description="false when MoveIt (which has its own robot_state_publisher) runs"),
            DeclareLaunchArgument("slot_layers", default_value="1", description="carton slot layers to draw (0..9)"),
            DeclareLaunchArgument("slot_file", default_value="",
                                  description="planner YAML of the cartons to draw (empty: the 11-per-layer pattern)"),
            DeclareLaunchArgument("map_path", default_value=""),
            DeclareLaunchArgument("rviz", default_value="true"),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="tile_view_robot_state_publisher",
                output="log",
                parameters=[{"robot_description": urdf}],
                remappings=[("joint_states", "/tile_view/joint_states")],
                condition=IfCondition(robot_model),
            ),
            Node(
                package="wheel_robot_apriltag",
                executable="apriltag_tile_cell_viz",
                output="screen",
                parameters=[
                    {
                        "map_path": ParameterValue(LaunchConfiguration("map_path"), value_type=str),
                        "slot_layers": ParameterValue(LaunchConfiguration("slot_layers"), value_type=int),
                        "slot_file": ParameterValue(LaunchConfiguration("slot_file"), value_type=str),
                        "joint_relay": ParameterValue(robot_model, value_type=bool),
                    }
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="tile_view_rviz",
                arguments=["-d", os.path.join(share, "config", "tile_view.rviz")],
                output="log",
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )
