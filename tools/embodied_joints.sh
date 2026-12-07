#!/usr/bin/env bash
# Publish embodiedStation joint feedback on /joint_states (URDF names, rad / m).
#
# Prerequisite: workstation backend on :8000
#   cd /home/nvidia/bkp/embodiedStation
#   conda run -n es uvicorn server.main:app --app-dir src --host 127.0.0.1 --port 8000
#
# Then, with localization / tile_view already up:
#   tools/embodied_joints.sh
#
# Do not run this together with tools/eai_bridge.sh: both publish /joint_states.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"

URL="${EMBODIED_URL:-http://127.0.0.1:8000}"
if ! curl -fsS --max-time 2 "${URL}/api/arm/state" >/dev/null; then
    echo "ERROR: embodiedStation is not reachable: ${URL}/api/arm/state" >&2
    echo "  Start it first: cd /home/nvidia/bkp/embodiedStation && conda run -n es uvicorn server.main:app --app-dir src --host 127.0.0.1 --port 8000" >&2
    exit 1
fi

exec ros2 launch wheel_robot_hw embodied_joints.launch.py "$@"
