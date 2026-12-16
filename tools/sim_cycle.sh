#!/usr/bin/env bash
# Step the first-layer cycle in Isaac Sim (wheel_robot_moveit) and log the joints reached.
#
#   tools/sim_cycle.sh                           # retarget_out/sim_cycle_layer1.yaml, pause before each stop
#   tools/sim_cycle.sh --pause state             # pause before every state
#   tools/sim_cycle.sh --slots 2,3 --pause none
#
# Uses the simulation workspace's ROS settings (SIM_WS, default ../wheel_robot_moveit), so it reaches
# Isaac Sim, move_group, tile_nav and left_arm_states started from that workspace's tools/*.sh.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM_WS="${SIM_WS:-$(cd "$ROOT/../wheel_robot_moveit" && pwd)}"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$SIM_WS/install/setup.bash"
set -u
# shellcheck disable=SC1091
source "$SIM_WS/tools/ros_env.sh"
# ~/.local numpy 1.26 breaks the ROS message extensions built for the system numpy 1.21
export PYTHONNOUSERSITE=1
cd "$ROOT"
exec python3 tools/sim_cycle.py "$@"
