#!/usr/bin/env bash
# Record a bag while driving a fixed route, for offline analysis of the tags and the motion.
#
#   tools/real_run.sh                       # bring the stack up first (it ends at pickup)
#   tools/record_survey.sh survey           # pallet-tag survey: every pallet face, far and close
#   tools/record_survey.sh speed            # long loop with pass-through corners, no stops on the way
#   tools/record_survey.sh speed fast       # same, name suffix "fast" (after restarting at a higher speed:
#                                           #   tools/real_run.sh stop
#                                           #   NAV_PARAMS="manual_max_linear:=0.25" tools/real_run.sh)
#
# survey: at each stop the chassis holds still for DWELL s (default 4) so both cameras see the
#   pallet tags from a known, fixed pose; overview stops 0.77 m from each face, then the
#   close park stops in front of every tag. Keep the torso and arms still and stay out of view.
# speed: 3 goals around the cell, about 20 m with long legs and pass-through corners.
#
# D435 images are large (raw ~40 MB/s). D435=raw (default for survey) | compressed | off (default for speed).
# Writes bags/<mode>_<time>[_<suffix>]/ with the bag, info.txt (commit, map, parameters) and goals.txt.
# Ctrl-C stops the route and closes the bag cleanly; the chassis stops at the e-stop or via
# tools/real_run.sh stop, not here.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-}"
SUFFIX="${2:-}"

SURVEY_GOALS=(
  pickup
  "0,-1.6,90" park_near_6 park_near_11 park_near_7
  "1.6,0,180" park_east_8 park_east_10 park_east_4
  "0,1.6,-90" park_far_3 park_far_2
  "-1.6,0,0" park_west_1 park_west_9 park_west_5
  pickup
)
SPEED_GOALS=(
  pickup
  "-1.6,1.6,0"
  "1.6,-0.8,0"
  pickup
)

case "$MODE" in
  survey) GOALS=("${SURVEY_GOALS[@]}"); D435="${D435:-raw}"; DWELL="${DWELL:-4.0}" ;;
  speed)  GOALS=("${SPEED_GOALS[@]}");  D435="${D435:-off}"; DWELL="${DWELL:-2.0}" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac

cd "$ROOT"
unset ROS_DOMAIN_ID
# shellcheck disable=SC1091
source "$ROOT/tools/ros_env_real.sh" >/dev/null
[ "${ROS_DOMAIN_ID:-}" = "0" ] || { echo "ROS_DOMAIN_ID is ${ROS_DOMAIN_ID:-unset}, expected 0" >&2; exit 1; }

if ! ros2 node list 2>/dev/null | grep -q '/apriltag_navigate$'; then
  echo "No navigator running. Start the stack with tools/real_run.sh first." >&2
  exit 1
fi

TOPICS=(
  /controller/odom /move/ManualMoveCmd /move/State
  /tf /tf_static /rosout /joint_states
  /apriltag/odom /apriltag/odom_smooth /apriltag/tag_fix /apriltag/status
  /apriltag/nav_status /apriltag/path /apriltag/goal /apriltag/arrived /apriltag/goto_name
  /apriltag/pallet /apriltag/pallet_waist
  /driver/camera/camera_front/image/Data
)
case "$D435" in
  raw)        TOPICS+=(/camera/camera/color/image_raw /camera/camera/color/camera_info) ;;
  compressed) TOPICS+=(/camera/camera/color/image_raw/compressed /camera/camera/color/camera_info) ;;
  off)        ;;
  *) echo "D435 must be raw, compressed or off" >&2; exit 1 ;;
esac

NAME="${MODE}_$(date +%Y%m%d_%H%M%S)${SUFFIX:+_$SUFFIX}"
OUT="$ROOT/bags/$NAME"
mkdir -p "$ROOT/bags"
FREE_GB=$(( $(df --output=avail -k "$ROOT/bags" | tail -1) / 1024 / 1024 ))
echo "Recording to $OUT (free ${FREE_GB} GB, D435=$D435)"
if [ "$D435" = raw ] && [ "$FREE_GB" -lt 25 ]; then
  echo "Less than 25 GB free for raw D435 images; use D435=compressed or free space." >&2
  exit 1
fi

ros2 bag record -o "$OUT" "${TOPICS[@]}" > "$ROOT/bags/$NAME.record.log" 2>&1 &
REC=$!
stop_recording() {
  if kill -0 "$REC" 2>/dev/null; then
    kill -INT "$REC" 2>/dev/null
    wait "$REC" 2>/dev/null
  fi
  mv "$ROOT/bags/$NAME.record.log" "$OUT/" 2>/dev/null || true
  echo "Bag closed: $OUT"
}
trap 'echo; echo "Interrupted."; stop_recording; exit 130' INT TERM
sleep 3
kill -0 "$REC" 2>/dev/null || { cat "$ROOT/bags/$NAME.record.log" >&2; exit 1; }

{
  echo "mode: $MODE $SUFFIX"
  echo "date: $(date -Iseconds)"
  echo "commit: $(git -C "$ROOT" rev-parse --short HEAD) $(git -C "$ROOT" log -1 --format=%s)"
  echo "uncommitted:"; git -C "$ROOT" status --short | sed 's/^/  /'
  echo "map: $(pgrep -af apriltag_tile_navigate | grep -o 'map_path:=[^ ]*' | head -1)"
  echo "D435: $D435   dwell: $DWELL"
  echo "--- navigator parameters"; ros2 param dump /apriltag_navigate 2>&1
  echo "--- localizer parameters"; ros2 param dump /apriltag_tile_localize 2>&1
} > "$OUT.info.txt"
printf '%s\n' "${GOALS[@]}" > "$OUT.goals.txt"
ros2 param set /apriltag_navigate dwell "$DWELL" >/dev/null

STATUS=0
for goal in "${GOALS[@]}"; do
  echo "== goal $goal  ($(date +%T))"
  if ! "$ROOT/tools/real_run.sh" goto "$goal"; then
    echo "Goal $goal did not arrive; stopping the route here." >&2
    STATUS=1
    break
  fi
  sleep 1
done
sleep 3
stop_recording
mv "$OUT.info.txt" "$OUT/info.txt" 2>/dev/null
mv "$OUT.goals.txt" "$OUT/goals.txt" 2>/dev/null
cp "$ROOT/log/real_run/navigate.log" "$OUT/navigate.log" 2>/dev/null || true
du -sh "$OUT"
exit $STATUS
