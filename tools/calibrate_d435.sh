#!/usr/bin/env bash
# Head-D435 mount calibration against the chassis camera: 2 wall tags (400, 401) resting on the
# baseboard + 2 floor tags (410, 411) butted against it (sheets: docs/calib_tags_A4.pdf). The waist
# never moves; diversity comes from 12 chassis stations, 1.1-1.5 m from the wall.
# Needs both cameras and tools/w1_joint_bridge.sh (waist joints on /joint_states).
#
#   tools/calibrate_d435.sh watch            # move the chassis freely; RViz shows the robot, the calibrated
#                                            # waist_yaw_Link -> d435_optical, tags, rays and the accuracy
#                                            # (both cameras' chassis poses compared at every still stop)
#   tools/calibrate_d435.sh check            # daily, ~30 s: park facing the wall 1.1-1.5 m away, hold still
#   tools/calibrate_d435.sh calibrate        # ~5-10 min: you drive; the node names each next station
#   DRIVE=1 tools/calibrate_d435.sh calibrate  # the node drives the chassis itself on /move/ManualMoveCmd
#                                            # (<= 5 cm/s, stops when it loses the wall tags; e-stop in hand)
#   tools/calibrate_d435.sh solve            # re-solve the last calibrate session (no robot needed)
#   tools/calibrate_d435.sh lens             # once: chassis-camera lens calibration with a checkerboard
#   RVIZ=0 in front of watch or calibrate skips the RViz window; ROBOT_MODEL=false skips the robot model.
#   Interactive calibrate stays in watch mode after the solve (WATCH_AFTER=0 exits right away).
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
VIEW_PID=""
VIEW_ARGS=()
if [ "${RVIZ:-1}" = "1" ] && { [ "$MODE" = "watch" ] || [ "$MODE" = "calibrate" ]; }; then
    # calib -> base_link here would give base_link a second parent next to the localizer's
    # world -> odom -> base_link, and a second robot model would fight over the arm links.
    if pgrep -f "[a]priltag_tile_localize" >/dev/null || pgrep -f "[t]ile_view_robot_state_publisher" >/dev/null; then
        echo "WARNING: tile_nav_real / tile_view_real is running: stop it, or the TF tree has two" >&2
        echo "         base_link parents and the RViz view jumps between them." >&2
    fi
    # Robot model, as in tools/tile_view_real.sh: ROBOT_MODEL=auto|false, URDF_PATH=... picks another.
    URDF="${URDF_PATH:-}"
    if [ -z "$URDF" ] && [ "${ROBOT_MODEL:-auto}" != "false" ]; then
        PREFIX="$(ros2 pkg prefix robot_description 2>/dev/null || true)"
        if [ -n "$PREFIX" ] && [ -f "$PREFIX/share/robot_description/urdf/wheel_robot/wheel_robot.urdf" ]; then
            URDF="$PREFIX/share/robot_description/urdf/wheel_robot/wheel_robot.urdf"
        elif [ -f "$ROOT/src/robot_description/urdf/wheel_robot/wheel_robot.urdf" ]; then
            URDF="$ROOT/src/robot_description/urdf/wheel_robot/wheel_robot.urdf"
            echo "NOTE: robot_description is not built: frames only, meshes will not load (colcon build it)." >&2
        fi
    fi
    LAUNCH_ARGS=(rviz_config:="$ROOT/src/wheel_robot_apriltag/config/calib_watch.rviz")
    if [ -n "$URDF" ]; then
        LAUNCH_ARGS+=(urdf_path:="$URDF")
        VIEW_ARGS+=(-p urdf_path:="$URDF")
        echo "Robot model: $URDF (waist from $JOINTS; d435_optical drawn on waist_yaw_Link with the calibrated mount)."
    fi
    echo "RViz fixed frame: calib. The text above the robot is the calibration, the live base_link -> d435_optical"
    echo "and the accuracy (also on /calib/accuracy). Stop the chassis ~3 s to take an accuracy sample. RVIZ=0 skips."
    ros2 launch "$ROOT/src/wheel_robot_apriltag/launch/calib_view.launch.py" "${LAUNCH_ARGS[@]}" >/dev/null 2>&1 &
    VIEW_PID=$!
fi
# After calibrate solves, stay in watch mode to show the new result (interactive runs; WATCH_AFTER=0 exits).
WATCH_AFTER_DEFAULT=0
[ "$MODE" = "calibrate" ] && [ "${RVIZ:-1}" = "1" ] && [ -t 0 ] && WATCH_AFTER_DEFAULT=1
if [ "${WATCH_AFTER:-$WATCH_AFTER_DEFAULT}" = "1" ] && [ "$MODE" = "calibrate" ]; then
    VIEW_ARGS+=(-p watch_after:=true)
    echo "After the solve the view stays up with the new calibration; Ctrl-C to finish."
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
    "${RATE[@]}" "${DRIVE_ARGS[@]}" "${LENS[@]}" "${VIEW_ARGS[@]}" "$@"
STATUS=$?
set -e
if [ -n "$VIEW_PID" ]; then
    kill "$VIEW_PID" 2>/dev/null || true
    wait "$VIEW_PID" 2>/dev/null || true
fi
exit "$STATUS"
