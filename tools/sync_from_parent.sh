#!/usr/bin/env bash
# Refresh this deploy tree from the parent wheel_robot_moveit workspace.
set -eo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$(cd "$HERE/.." && pwd)"
if [ ! -d "$PARENT/src/wheel_robot_apriltag" ]; then
    echo "Parent workspace not found at $PARENT" >&2
    exit 1
fi
echo "Syncing from $PARENT -> $HERE"
for pkg in driver wheel_robot_apriltag wheel_robot_nav wheel_robot_stack; do
    rsync -a --delete \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='test/' \
        "$PARENT/src/$pkg/" "$HERE/src/$pkg/"
done
# Drop sim-only again
rm -f \
    "$HERE/src/wheel_robot_apriltag/wheel_robot_apriltag/floor_scene.py" \
    "$HERE/src/wheel_robot_apriltag/wheel_robot_apriltag/floor_scene_1x1.py" \
    "$HERE/src/wheel_robot_apriltag/wheel_robot_apriltag/scene.py" \
    "$HERE/src/wheel_robot_apriltag/wheel_robot_apriltag/synthetic.py" \
    "$HERE/src/wheel_robot_apriltag/wheel_robot_apriltag/localization_eval.py" \
    "$HERE/src/wheel_robot_apriltag/launch/apriltag_nav.launch.py" \
    "$HERE/src/wheel_robot_apriltag/launch/apriltag_tour.launch.py" \
    "$HERE/src/wheel_robot_apriltag/launch/tile_nav.launch.py" \
    "$HERE/src/wheel_robot_nav/launch/navigation.launch.py" \
    "$HERE/src/wheel_robot_nav/launch/navigation_moveit.launch.py"
cp -a "$PARENT/wheel_robot_floor_tags_1x1.json" "$HERE/"
cp -a "$PARENT/wheel_robot_floor_tags_1x1.json" "$HERE/maps/"
[ -f "$PARENT/wheel_robot_floor_tags_1x1_v2.json" ] && cp -a "$PARENT/wheel_robot_floor_tags_1x1_v2.json" "$HERE/maps/"
# Keep this tree's trimmed setup.py / README / tools overrides if present after sync:
# re-apply deploy setup.py from git-less templates stored here
echo "Synced packages. Re-check setup.py launch lists if parent added files, then tools/build.sh"
