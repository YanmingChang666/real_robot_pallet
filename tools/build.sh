#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
cd "$ROOT"
colcon build --symlink-install "$@"
echo "Built. Next: source $ROOT/install/setup.bash  (or tools/ros_env_real.sh)"
