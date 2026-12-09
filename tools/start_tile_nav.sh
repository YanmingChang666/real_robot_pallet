#!/usr/bin/env bash
# Daily start: check the head-D435 calibration, then start tile localization with it.
#
#   tools/start_tile_nav.sh                       # park facing the calibration wall first
#   tools/start_tile_nav.sh navigate:=true goals:="C2@0"
#
# PASS  -> tools/tile_nav_real.sh starts with calib/d435_calib.json loaded.
# FAIL  -> choose: [c]alibrate now, [r]un with the old calibration, [q]uit.
# SKIP_D435_CHECK=1 starts without checking (e.g. the robot is not at the wall).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CALIB="$ROOT/calib/d435_calib.json"
if [ "${SKIP_D435_CHECK:-0}" != "1" ]; then
    if [ ! -f "$CALIB" ]; then
        echo "No D435 calibration yet ($CALIB)." >&2
        answer="c"
    else
        echo "== D435 calibration check: park facing the calibration wall 0.9-1.4 m away and hold still =="
        if timeout 90 "$ROOT/tools/calibrate_d435.sh" check; then
            answer="ok"
        else
            answer=""
        fi
    fi
    if [ "$answer" != "ok" ]; then
        if [ -z "$answer" ]; then
            if [ -t 0 ]; then
                read -r -p "Check failed. [c]alibrate now, [r]un with the old calibration, [q]uit? " answer
            else
                answer="q"
            fi
        fi
        case "$answer" in
            c|C)
                WATCH_AFTER=0 "$ROOT/tools/calibrate_d435.sh" calibrate || { echo "Calibration did not pass; not starting." >&2; exit 1; } ;;
            r|R)
                echo "Starting with the old calibration." >&2 ;;
            *)
                echo "Not starting." >&2; exit 1 ;;
        esac
    fi
fi
# The checked D435 is used for localization unless d435_image is given explicitly.
D435_ARGS=()
case " $* " in
    *" d435_image:="*) ;;
    *) D435_ARGS=(d435_image:="${D435_IMAGE:-/camera/camera/color/image_raw}" d435_info:="${D435_INFO:-/camera/camera/color/camera_info}") ;;
esac
exec "$ROOT/tools/tile_nav_real.sh" "${D435_ARGS[@]}" "$@"
