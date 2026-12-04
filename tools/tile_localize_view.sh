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
  echo "  WARNING: /apriltag/odom 无频率 — 先开 tools/tile_nav_d435.sh 与 D435" >&2
timeout 2 ros2 topic hz /camera/camera/color/image_raw 2>/dev/null | head -2 || \
  echo "  WARNING: D435 彩色图无数据 — 先用 ros_env_real.sh 启动 rs_launch.py" >&2

exec rviz2 -d "$CFG"
