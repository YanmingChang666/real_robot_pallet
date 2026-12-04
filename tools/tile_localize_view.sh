#!/usr/bin/env bash
# RViz for D435 AprilTag localization only (no point cloud, no RobotModel).
#
# Prerequisite:
#   1) D435 publishing /camera/camera/color/image_raw  (same Cyclone env)
#   2) tools/tile_nav_d435.sh running
#
# Shows: D435 image, /apriltag/odom arrow, TF world/odom/base_link, tag markers
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"

CFG_SRC="$ROOT/src/wheel_robot_apriltag/config/localize_d435.rviz"
CFG_INST="$ROOT/install/wheel_robot_apriltag/share/wheel_robot_apriltag/config/localize_d435.rviz"
CFG="$CFG_SRC"
[ -f "$CFG_INST" ] && CFG="$CFG_INST"

echo "== D435 localization RViz =="
echo "  Fixed Frame: world"
echo "  Image: /camera/camera/color/image_raw"
echo "  Pose:  /apriltag/odom"
echo "  config: $CFG"

# Quick diagnostics (non-fatal)
timeout 2 ros2 topic hz /apriltag/odom 2>/dev/null | head -2 || \
  echo "  WARNING: /apriltag/odom has no rate — start tools/tile_nav_d435.sh and the D435 first" >&2
timeout 2 ros2 topic hz /camera/camera/color/image_raw 2>/dev/null | head -2 || \
  echo "  WARNING: D435 color image has no data — start rs_launch.py with ros_env_real.sh first" >&2

exec rviz2 -d "$CFG"
