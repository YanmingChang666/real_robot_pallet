#!/usr/bin/env bash
# Head-D435 mount calibration against the chassis camera: 2 wall tags (400, 401) resting on the
# baseboard + 2 floor tags (410, 411) butted against it (sheets: docs/calib_tags_A4.pdf). The waist
# never moves; diversity comes from 12 chassis stations, 1.1-1.5 m from the wall.
# Needs both cameras and tools/w1_joint_bridge.sh (waist joints on /joint_states).
#
#   tools/calibrate_d435.sh watch            # move freely; RViz shows tags, views, distance and accuracy
#   tools/calibrate_d435.sh check            # daily, ~30 s: park facing the wall 1.1-1.5 m away, hold still
#   tools/calibrate_d435.sh calibrate        # ~5-10 min: you drive; the node names each next station
#   DRIVE=1 tools/calibrate_d435.sh calibrate  # the node drives the chassis itself on /move/ManualMoveCmd
#                                            # (<= 5 cm/s, stops when it loses the wall tags; e-stop in hand)
#   tools/calibrate_d435.sh solve            # re-solve the last calibrate session (no robot needed)
#   tools/calibrate_d435.sh lens             # once: chassis-camera lens calibration with a checkerboard
#   RVIZ=0 in front of watch or calibrate skips the RViz window.
#
# Different baseboard (default 100 mm high, 15 mm thick)? Once, then rebuild:
#   python3 src/wheel_robot_apriltag/wheel_robot_apriltag/calib_layout.py --baseboard-height H --baseboard-thickness T
# and print matching sheets from the sim repo (tools/make_calib_sheets.py).
#
# Extra ROS arguments pass through (-p name:=value).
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
# shellcheck source=tools/tag_map.sh
source "$ROOT/tools/tag_map.sh"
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
    watch)
        CAPTURES="$CALIB/captures/watch_unused.json" ;;
    solve)
        CAPTURES="$(ls -t "$CALIB"/captures/session_*.json 2>/dev/null | head -1 || true)"
        if [ -z "$CAPTURES" ]; then echo "No calibrate session in $CALIB/captures" >&2; exit 2; fi
        echo "Re-solving $CAPTURES" ;;
    *)
        echo "usage: tools/calibrate_d435.sh [watch|check|calibrate|solve|lens] [ROS args]" >&2; exit 2 ;;
esac
# Detection runs single-threaded here (~1/3 s per 1280x720 frame, see tag_fusion.Detector), so each
# camera gets ~1.5 processed frames/s: a longer still window, a slower lost-tags stop, slow driving.
RATE=(-p stable_seconds:=2.5 -p lost_seconds:=1.5)
DRIVE_ARGS=()
if [ "${DRIVE:-0}" = "1" ] && [ "$MODE" = "calibrate" ]; then
    DRIVE_ARGS=(-p drive:=true -p manual_move:=true -p max_speed:=0.05 -p max_turn:=0.12)
fi
RVIZ_PID=""
if [ "$MODE" = "watch" ] || { [ "$MODE" = "calibrate" ] && [ "${RVIZ:-1}" = "1" ]; }; then
    RVIZ_CFG="$ROOT/src/wheel_robot_apriltag/config/calib_watch.rviz"
    echo "RViz fixed frame: calib. Tags, camera cones and distances are on /calib/view."
    echo "Accuracy text is also on /calib/accuracy. RVIZ=0 skips this window."
    ros2 run rviz2 rviz2 -d "$RVIZ_CFG" &
    RVIZ_PID=$!
fi
set +e
ros2 run wheel_robot_apriltag apriltag_d435_calib --ros-args \
    -p mode:="$MODE" \
    -p map_path:="$MAP" \
    -p output:="$CALIB/d435_calib.json" \
    -p captures_file:="$CAPTURES" \
    -p front_image:="$FRONT_IMAGE" \
    -p front_info:=none \
    -p d435_image:="$D435_IMAGE" \
    -p d435_info:="$D435_INFO" \
    -p joint_states_topic:="$JOINTS" \
    "${RATE[@]}" "${DRIVE_ARGS[@]}" "${LENS[@]}" "$@"
STATUS=$?
set -e
if [ -n "$RVIZ_PID" ]; then
    kill "$RVIZ_PID" 2>/dev/null || true
fi
exit "$STATUS"
