"""Real-robot RViz: floor tags, the robot, and what each camera reads.

Frames
    world -> odom -> base_link              (apriltag_tile_localize, tools/tile_nav_real.sh)
                       base_link -> camera_front, d435_optical   (from the tag map, this launch)
                       base_link -> arm / torso links            (robot model, when available)
    world -> pallet, world -> pallet_map

Topics drawn
    /apriltag/cell   tiles + names, pallet, slots, stops       (this launch)
    /apriltag/robot  chassis footprint, camera fields of view  (this launch)
    /apriltag/tags   every printed tag in the map              (localizer)
    /apriltag/seen   camera -> tag lines per image: green used, orange refused  (localizer)
    /apriltag/odom, /apriltag/tag_fix, camera images

Web page: ``web:=true`` also starts apriltag_tile_web_view, the same content
at http://<robot-ip>:8080/ for any browser on the network; ``rviz:=false``
leaves RViz out (no display needed). ``web_port`` picks the port.

Robot model: copies the upper body from ``/joint_states`` (lift, waist, both
arms) onto ``/tile_view/joint_states``. Wheel joints stay at 0. Needs the
``robot_description`` package (URDF + meshes); without it only the chassis
footprint is drawn. ``robot_model:=true`` insists, ``false`` skips, ``auto``
(default) uses it if found. ``urdf_path:=/path/robot.urdf`` picks another URDF.

    source tools/ros_env_real.sh
    tools/tile_nav_d435.sh          # localization + wheel bridge
    tools/w1_joint_bridge.sh        # arm, waist, and lift joint states
    tools/tile_view_real.sh         # this view

The camera_front pose comes from the tag map (cameras.front_cam), the same one
the localizer uses. If tools/sensor_view_real.sh runs too, start it with
publish_static_tf:=false so there is only one camera_front transform.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _robot_urdf(context):
    explicit = LaunchConfiguration("urdf_path").perform(context).strip()
    mode = LaunchConfiguration("robot_model").perform(context).strip().lower()
    if mode == "false":
        return None, "robot_model:=false"
    if explicit:
        if not os.path.isfile(explicit):
            raise RuntimeError(f"urdf_path {explicit} does not exist")
        return explicit, f"URDF {explicit}"
    try:
        path = os.path.join(get_package_share_directory("robot_description"), "urdf", "wheel_robot", "wheel_robot.urdf")
    except PackageNotFoundError:
        path = None
    if path and os.path.isfile(path):
        return path, f"URDF {path}"
    if mode == "true":
        raise RuntimeError("robot_model:=true but the robot_description package (URDF + meshes) is not installed")
    return None, "robot_description not installed: chassis footprint only"


def _nodes(context, *args, **kwargs):
    urdf_path, why = _robot_urdf(context)
    actions = [LogInfo(msg=f"tile_view_real robot model: {why}")]
    map_path = LaunchConfiguration("map_path").perform(context)
    if urdf_path:
        with open(urdf_path) as handle:
            urdf = handle.read()
        actions.append(
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="tile_view_robot_state_publisher",
                output="log",
                parameters=[{"robot_description": urdf}],
                remappings=[("joint_states", "/tile_view/joint_states")],
            )
        )
    actions.append(
        Node(
            package="wheel_robot_apriltag",
            executable="apriltag_tile_cell_viz",
            output="screen",
            parameters=[
                {
                    "map_path": map_path,
                    "slot_layers": int(LaunchConfiguration("slot_layers").perform(context)),
                    "slot_file": LaunchConfiguration("slot_file").perform(context),
                    "joint_relay": urdf_path is not None,
                    "joint_states_in": LaunchConfiguration("joint_states_in").perform(context),
                    "urdf_path": urdf_path or "",
                    "front_frame": LaunchConfiguration("front_frame").perform(context),
                    "d435_frame": LaunchConfiguration("d435_frame").perform(context),
                    "d435_static": LaunchConfiguration("d435_static").perform(context).lower() == "true",
                }
            ],
        )
    )
    if LaunchConfiguration("web").perform(context).lower() == "true":
        actions.append(
            Node(
                package="wheel_robot_apriltag",
                executable="apriltag_tile_web_view",
                output="screen",
                parameters=[
                    {
                        "map_path": map_path,
                        "urdf_path": urdf_path or "",
                        "port": int(LaunchConfiguration("web_port").perform(context)),
                        "joint_states": LaunchConfiguration("joint_states_in").perform(context),
                        "d435_image": LaunchConfiguration("web_d435_image").perform(context),
                        "front_image": LaunchConfiguration("web_front_image").perform(context),
                    }
                ],
            )
        )
    if LaunchConfiguration("rviz").perform(context).lower() == "true":
        share = get_package_share_directory("wheel_robot_apriltag")
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="tile_view_real_rviz",
                arguments=["-d", os.path.join(share, "config", "tile_view_real.rviz")],
                output="log",
            )
        )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("map_path", default_value="", description="tag map JSON (tools/tile_view_real.sh passes maps/)"),
            DeclareLaunchArgument("robot_model", default_value="auto", description="auto | true | false"),
            DeclareLaunchArgument("urdf_path", default_value=""),
            DeclareLaunchArgument(
                "joint_states_in",
                default_value="/joint_states",
                description="Upper-body JointState topics (lift, waist, arms). Wheels are ignored.",
            ),
            DeclareLaunchArgument("front_frame", default_value="camera_front", description="frame_id of the chassis camera images"),
            DeclareLaunchArgument("d435_frame", default_value="d435_optical"),
            DeclareLaunchArgument("d435_static", default_value="true",
                                  description="false once the D435 is calibrated (the localizer publishes its moving pose)"),
            DeclareLaunchArgument("slot_layers", default_value="1"),
            DeclareLaunchArgument("slot_file", default_value="",
                                  description="planner YAML of the cartons to draw (empty: the 11-per-layer pattern)"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("web", default_value="false",
                                  description="true: also serve this view as a web page (apriltag_tile_web_view)"),
            DeclareLaunchArgument("web_port", default_value="8080"),
            DeclareLaunchArgument("web_d435_image", default_value="/camera/camera/color/image_raw"),
            DeclareLaunchArgument("web_front_image", default_value="/driver/camera/camera_front/image/Data",
                                  description="none: no chassis camera panel"),
            OpaqueFunction(function=_nodes),
        ]
    )
