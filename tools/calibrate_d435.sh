#!/usr/bin/env bash
# Head-D435 mount calibration against the chassis camera, using the wall + floor
# calibration tags (IDs 400-403 on the wall, 410-415 on the floor; sheets in
# docs/calib_tags_A4.pdf). Needs both cameras and the EAI bridge (torso joint
# states) running.
#
#   tools/calibrate_d435.sh check       # daily, ~30 s: park facing the wall 0.9-1.4 m away, hold still
#   tools/calibrate_d435.sh calibrate   # ~15 min: drive between stops; captures are automatic
#   tools/calibrate_d435.sh solve       # re-solve the last calibrate session (no robot needed)
#   tools/calibrate_d435.sh lens        # once: chassis-camera lens calibration with a checkerboard
#
# Extra ROS arguments pass through, e.g.
#   tools/calibrate_d435.sh calibrate -p torso_offsets:="0.03,0,0;0,-0.05,0;0,0,0.12"
# (the waist then steps through those lift/pitch/yaw offsets at every stop and returns).
#
# Results in calib/: d435_calib.json (used by tile_nav_real.sh / tile_view_real.sh),
# front_cam.yaml (lens), captures/ (raw data), history/ (previous calibrations).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=tools/ros_env_real.sh
source "$ROOT/tools/ros_env_real.sh" >/dev/null
MODE="${1:-check}"
shift || true
CALIB="$ROOT/calib"
mkdir -p "$CALIB/captures"
MAP="$ROOT/wheel_robot_floor_tags_1x1.json"
[ -f "$ROOT/maps/wheel_robot_floor_tags_1x1.json" ] && MAP="$ROOT/maps/wheel_robot_floor_tags_1x1.json"
FRONT_IMAGE="${FRONT_IMAGE:-/driver/camera/camera_front/image/Data}"
D435_IMAGE="${D435_IMAGE:-/camera/camera/color/image_raw}"
D435_INFO="${D435_INFO:-/camera/camera/color/camera_info}"
JOINTS="${JOINT_STATES:-/joint_states}"

if [ "$MODE" = "lens" ]; then
    # Checkerboard: inner corners and square size (metres). Print one, glue it flat.
    SIZE="${BOARD_SIZE:-8x6}"
    SQUARE="${BOARD_SQUARE:-0.025}"
    echo "Lens calibration of the chassis camera ($FRONT_IMAGE), board $SIZE squares of $SQUARE m."
    echo "Move the board around the whole image (near/far, tilted) until CALIBRATE lights up,"
    echo "press CALIBRATE, then SAVE, then close the window."
    rm -f /tmp/calibrationdata.tar.gz
    ros2 run camera_calibration cameracalibrator --size "$SIZE" --square "$SQUARE" --no-service-check \
        --ros-args -r image:="$FRONT_IMAGE" || true
    if [ ! -f /tmp/calibrationdata.tar.gz ]; then
        echo "No /tmp/calibrationdata.tar.gz: SAVE was not pressed. Nothing changed." >&2
        exit 1
    fi
    tar -xzf /tmp/calibrationdata.tar.gz -C "$CALIB" ost.yaml
    [ -f "$CALIB/front_cam.yaml" ] && cp "$CALIB/front_cam.yaml" "$CALIB/front_cam.$(date +%Y%m%d_%H%M%S).yaml"
    mv "$CALIB/ost.yaml" "$CALIB/front_cam.yaml"
    echo "Saved $CALIB/front_cam.yaml. Run: tools/calibrate_d435.sh calibrate"
    exit 0
fi

LENS=()
if [ -f "$CALIB/front_cam.yaml" ]; then
    LENS=(-p front_camera_yaml:="$CALIB/front_cam.yaml")
else
    echo "WARNING: no $CALIB/front_cam.yaml: the chassis camera lens is uncalibrated (map default)." >&2
    echo "         Distances it measures may be off by a few percent. Run: tools/calibrate_d435.sh lens" >&2
fi
case "$MODE" in
    check)
        CAPTURES="$CALIB/captures/check_latest.json" ;;
    calibrate)
        CAPTURES="$CALIB/captures/session_$(date +%Y%m%d_%H%M%S).json" ;;
    solve)
        CAPTURES="$(ls -t "$CALIB"/captures/session_*.json 2>/dev/null | head -1 || true)"
        if [ -z "$CAPTURES" ]; then echo "No calibrate session in $CALIB/captures" >&2; exit 2; fi
        echo "Re-solving $CAPTURES" ;;
    *)
        echo "usage: tools/calibrate_d435.sh [check|calibrate|solve|lens] [ROS args]" >&2; exit 2 ;;
esac
exec ros2 run wheel_robot_apriltag apriltag_d435_calib --ros-args \
    -p mode:="$MODE" \
    -p map_path:="$MAP" \
    -p output:="$CALIB/d435_calib.json" \
    -p captures_file:="$CAPTURES" \
    -p front_image:="$FRONT_IMAGE" \
    -p front_info:=none \
    -p d435_image:="$D435_IMAGE" \
    -p d435_info:="$D435_INFO" \
    -p joint_states_topic:="$JOINTS" \
    "${LENS[@]}" "$@"
