#!/usr/bin/env bash
# RViz on the real robot: floor tags, chassis, camera views, the lines from the
# camera to each tag it reads, and (with robot_description) the arm model.
#
# Prerequisite: tools/tile_nav_real.sh running (world -> odom -> base_link, /apriltag/*).
#
#     tools/tile_view_real.sh
#     tools/tile_view_real.sh robot_model:=false      # chassis footprint only
#     tools/tile_view_real.sh slot_layers:=3
#
# If tools/sensor_view_real.sh runs at the same time, start it with
# publish_static_tf:=false: this view publishes base_link -> camera_front from the
# tag map, the same pose the localizer uses.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"
MAP="$ROOT/wheel_robot_floor_tags_1x1.json"
[ -f "$ROOT/maps/wheel_robot_floor_tags_1x1.json" ] && MAP="$ROOT/maps/wheel_robot_floor_tags_1x1.json"
if pgrep -f "[s]ensor_view_real.launch.py" >/dev/null && ! pgrep -f "[s]ensor_view_real.launch.py.*publish_static_tf:=false" >/dev/null; then
    echo "WARNING: sensor_view_real also publishes base_link -> camera_front. Restart it with publish_static_tf:=false." >&2
fi
timeout 3 ros2 topic hz /apriltag/odom 2>/dev/null | head -2 || \
    echo "WARNING: /apriltag/odom is silent: start tools/tile_nav_real.sh first" >&2
VIEW_ARGS=()
# Calibrated: the localizer publishes the D435's moving pose, so no fixed copy here.
[ -f "$ROOT/calib/d435_calib.json" ] && VIEW_ARGS+=(d435_static:=false)
exec ros2 launch wheel_robot_apriltag tile_view_real.launch.py map_path:="$MAP" "${VIEW_ARGS[@]}" "$@"
