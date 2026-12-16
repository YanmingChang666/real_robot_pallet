#!/usr/bin/env bash
# RViz of a place plan's cartons on the tile cell, on this PC: no robot, no navigator, no Isaac.
#
#   tools/plan_view.sh                                                  # seven_v2, 3 layers
#   tools/plan_view.sh src/wheel_robot_stack/config/seven_place_poses.yaml
#   tools/plan_view.sh src/wheel_robot_stack/config/ring8_place_poses.yaml 1
#
# Uses the simulation workspace's build of wheel_robot_apriltag (SIM_WS, default
# ../wheel_robot_moveit). Without the localizer nobody publishes world -> pallet,
# so this publishes it at the map's pallet (world = pallet_map). Runs on its own
# ROS domain (PLAN_VIEW_DOMAIN, default 78), so it does not mix with a robot or a
# running simulation.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM_WS="${SIM_WS:-$(cd "$ROOT/../wheel_robot_moveit" && pwd)}"
PLAN="$(realpath "${1:-$ROOT/src/wheel_robot_stack/config/seven_v2_place_poses.yaml}")"
LAYERS="${2:-3}"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$SIM_WS/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${PLAN_VIEW_DOMAIN:-78}"
export ROS_LOCALHOST_ONLY=1
# ~/.local numpy 1.26 breaks the ROS message extensions built for the system numpy 1.21
export PYTHONNOUSERSITE=1
ros2 run tf2_ros static_transform_publisher --frame-id world --child-frame-id pallet >/dev/null 2>&1 &
TF_PID=$!
trap 'kill $TF_PID 2>/dev/null' EXIT
echo "plan: $PLAN ($LAYERS layer(s)); close RViz or Ctrl-C to quit"
ros2 launch wheel_robot_apriltag tile_view.launch.py robot_model:=false \
    map_path:="$ROOT/wheel_robot_floor_tags_1x1.json" slot_file:="$PLAN" slot_layers:="$LAYERS" "${@:3}"
