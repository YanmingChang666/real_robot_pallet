#!/usr/bin/env bash
# Read-only bridge: W1 arm / waist / lift JSON -> /joint_states for RViz.
# Does not enable servos or send joint targets.
#
# The W1 drivers stay on FastRTPS domain 21. This script stays on the navigation
# CycloneDDS domain and only publishes sensor_msgs/JointState.
#
#     source tools/ros_env_real.sh   # optional; this script sources it
#     tools/w1_joint_bridge.sh
#
# Then, in the visualization terminal, tools/tile_view_real.sh draws the URDF
# from /joint_states. This is the only publisher of that topic.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"
exec ros2 run wheel_robot_hw w1_joint_bridge --ros-args "$@"
