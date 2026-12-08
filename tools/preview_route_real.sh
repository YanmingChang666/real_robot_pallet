#!/usr/bin/env bash
# Preview navigation routes on the real robot WITHOUT moving it: plans each goal,
# draws the route and where the four wheels will roll (red = on a tag sheet) in
# RViz, and prints the planned wheel-on-paper metres per goal.
#
#   tools/preview_route_real.sh "park_west_1;park_far_2;pickup"          # from the localized pose
#   START=pickup tools/preview_route_real.sh "park_west_1;park_far_2"    # no localization needed
#   AVOID_SHEETS=false tools/preview_route_real.sh "..."                 # the old routes, to compare
#   TAG_MAP=v2 START=pickup tools/preview_route_real.sh "..."           # try the v2 layout (no robot motion)
#
# Open tools/tile_view_real.sh alongside to see it. Then drive for real with
#   tools/tile_nav_real.sh navigate:=true goals:="..."
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh" >/dev/null
GOALS="${1:?usage: tools/preview_route_real.sh \"goal1;goal2;...\"}"
# shellcheck source=tools/tag_map.sh
source "$ROOT/tools/tag_map.sh"
exec ros2 run wheel_robot_apriltag apriltag_tile_navigate --ros-args \
    -p map_path:="$MAP" -p goals:="$GOALS" -p execute:=false -p serve:=false -p dwell:=2.0 \
    -p dry_start:="${START:-}" -p avoid_sheets:="${AVOID_SHEETS:-true}"
