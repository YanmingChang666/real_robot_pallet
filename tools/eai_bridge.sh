#!/usr/bin/env bash
# Start EAI-PX HTTP ↔ ROS bridge (arms/torso). Chassis stays on Cyclone domain 0.
#
# Prerequisite: EAI-PX Backend listening on :8800
#   bash .../EAI-PX/deploy/nx/start.sh
#
#     tools/eai_bridge.sh
# Then (another terminal):
#     ros2 service call /eai_px_bridge/enable_arms std_srvs/srv/Trigger {}
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"

START_SH="${EAI_PX_START:-$HOME/EAI-PX-Client/EAI-PX-NX-20261020-2142/EAI-PX/deploy/nx/start.sh}"
if ! curl -fsS --max-time 2 "${EAI_PX_URL}/api/robot/status" >/dev/null; then
    echo "ERROR: EAI-PX Backend not reachable at $EAI_PX_URL (Connection refused = not started)." >&2
    echo "  1) Start Backend first:" >&2
    echo "       bash $START_SH" >&2
    echo "  2) Wait until: curl -fsS ${EAI_PX_URL}/api/robot/status" >&2
    echo "  3) Then re-run: tools/eai_bridge.sh" >&2
    echo "Without Backend there is no /joint_states → RViz arms stay at 0." >&2
    exit 1
fi

exec ros2 launch wheel_robot_hw eai_px_bridge.launch.py "$@"
