#!/usr/bin/env bash
# AprilTag localization using ONLY the head D435 (official realsense topics).
# No chassis front camera. No point cloud.
#
# Terminal A — camera (same Cyclone env!):
#   source tools/ros_env_real.sh
#   ros2 launch realsense2_camera rs_launch.py \
#     rgb_camera.color_profile:=1280,720,30 \
#     depth_module.depth_profile:=1280,720,15 \
#     align_depth.enable:=true enable_color:=true enable_depth:=true
#
# Terminal B — this script:
#   tools/tile_nav_d435.sh
#   tools/tile_nav_d435.sh navigate:=true goals:="C2@0"
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# ros2 launch rejects bare `front_image:=`; use sentinel `none` (node skips it).
exec "$ROOT/tools/tile_nav_real.sh" \
  front_image:=none \
  front_info:=none \
  d435_image:=/camera/camera/color/image_raw \
  d435_info:=/camera/camera/color/camera_info \
  "$@"
