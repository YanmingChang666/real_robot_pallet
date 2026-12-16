#!/usr/bin/env bash
# Put the robot straight at a stop with given joints and check them (no Isaac, no driving).
#
#   tools/pose_check.sh                                    # newest retarget_out/*.yaml, report only
#   tools/pose_check.sh retarget_out/park_far_2_<time>.yaml --view
#   tools/pose_check.sh --stop park_east_4 --measured=1.0961,0.3652,179.4 --view
#
# Runs from source (this PC does not build wheel_robot_nav: the Linkhou driver packages are missing);
# robot_description is taken from this workspace's install/ (colcon build --packages-select robot_description).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
[ -f "$ROOT/install/setup.bash" ] && source "$ROOT/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${POSE_CHECK_DOMAIN:-77}"   # its own domain: does not reach a robot or a running simulation
export PYTHONPATH="$ROOT/src/wheel_robot_stack:$ROOT/src/wheel_robot_nav${PYTHONPATH:+:$PYTHONPATH}"
# ~/.local numpy 1.26 breaks the ROS message extensions built for the system numpy 1.21
export PYTHONNOUSERSITE=1
cd "$ROOT"
exec python3 -m wheel_robot_stack.pose_check "$@"
