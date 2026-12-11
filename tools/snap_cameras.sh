#!/usr/bin/env bash
# Save one photo from each camera shown in tools/tile_view_real.sh.
#
#   source tools/ros_env_real.sh   # this script sources it
#   tools/snap_cameras.sh
#   tools/snap_cameras.sh --count 5 --period 0.5
#   tools/snap_cameras.sh --serve
#
# Cameras: d435 (/camera/camera/color/image_raw)
#          camera_front (/driver/camera/camera_front/image/Data)
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"
exec python3 "$ROOT/tools/snap_cameras.py" "$@"
