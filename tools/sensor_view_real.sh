#!/usr/bin/env bash
# RViz: Linkhou front camera image + lidar / camera point clouds.
#
#     tools/sensor_view_real.sh
#
# Requires working DDS to the robot (source tools/ros_env_real.sh).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"
exec ros2 launch wheel_robot_nav sensor_view_real.launch.py "$@"
