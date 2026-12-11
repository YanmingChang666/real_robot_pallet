#!/usr/bin/env bash
# Real-robot AprilTag tile localization (Linkhou chassis on NX).
#
# Defaults (after rebuild): chassis front camera only; optional head D435 via args.
#
# Prerequisites:
#   1) Linkhou chassis online (192.168.254.100), Cyclone env via ros_env_real.sh
#   2) Optional: local RealSense → pass d435_image:=/camera/camera/color/image_raw
#
# Usage:
#   tools/tile_nav_real.sh
#   tools/tile_nav_real.sh navigate:=true goals:="C2@0"
#   tools/tile_nav_real.sh d435_image:=/camera/camera/color/image_raw \
#                          d435_info:=/camera/camera/color/camera_info
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh"

# Floor-tag map: tools/use_tag_map.sh v1|v2 (or TAG_MAP=v2 for one run).
# shellcheck source=tools/tag_map.sh
source "$ROOT/tools/tag_map.sh"

if pgrep -f "[t]ile_nav.launch.py" >/dev/null; then
    echo "tile_nav.launch.py (sim) is running; stop it first." >&2
    exit 1
fi
if pgrep -f "[t]ile_nav_real.launch.py" >/dev/null; then
    echo "tile_nav_real.launch.py is already running; stop it first." >&2
    exit 1
fi

# Calibrations from tools/calibrate_d435.sh, when present.
CALIB_ARGS=()
if [ -f "$ROOT/calib/d435_calib.json" ]; then
    CALIB_ARGS+=(d435_calib:="$ROOT/calib/d435_calib.json")
else
    echo "NOTE: no calib/d435_calib.json: the head D435 uses the map's fixed pose (waist at zero)." >&2
fi
[ -f "$ROOT/calib/front_cam.yaml" ] && CALIB_ARGS+=(front_camera_yaml:="$ROOT/calib/front_cam.yaml")
# D435 lens (tools/import_stereo_calib.py writes it from the embodiedStation calibration).
[ -f "$ROOT/calib/d435_cam.yaml" ] && CALIB_ARGS+=(d435_camera_yaml:="$ROOT/calib/d435_cam.yaml")
exec ros2 launch wheel_robot_apriltag tile_nav_real.launch.py \
    map_path:="$MAP" \
    "${CALIB_ARGS[@]}" \
    "$@"
