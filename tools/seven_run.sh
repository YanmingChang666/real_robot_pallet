#!/usr/bin/env bash
# Run the 3-layer, 7-per-layer stack goal by goal (see tools/seven_run.py).
#   tools/seven_run.sh --dry-run
#   tools/seven_run.sh [--layers 1,2,3] [--start 2-1] [--done-topic /arm_done]
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"
export PYTHONNOUSERSITE=1  # ROS message extensions are built for the system numpy
cd "$ROOT"
exec python3 tools/seven_run.py "$@"
