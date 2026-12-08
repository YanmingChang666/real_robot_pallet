# Sourced by the real-robot scripts: picks the floor-tag map so that navigation,
# RViz, route preview and D435 calibration always use the same one.
#
#   choice: $TAG_MAP (one run) > maps/ACTIVE_MAP (tools/use_tag_map.sh) > v1
#   values: v1 (original layout), v2 (wheels-off-paper layout), or a JSON path
#
# Sets MAP (absolute path) and MAP_NAME. The map must match the sheets on the floor.
_tag_map_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_tag_map_choice="${TAG_MAP:-}"
if [ -z "$_tag_map_choice" ] && [ -f "$_tag_map_root/maps/ACTIVE_MAP" ]; then
    _tag_map_choice="$(tr -d '[:space:]' < "$_tag_map_root/maps/ACTIVE_MAP")"
fi
case "${_tag_map_choice:-v1}" in
    v1) MAP="$_tag_map_root/maps/wheel_robot_floor_tags_1x1.json"
        [ -f "$MAP" ] || MAP="$_tag_map_root/wheel_robot_floor_tags_1x1.json" ;;
    v2) MAP="$_tag_map_root/maps/wheel_robot_floor_tags_1x1_v2.json" ;;
    *)  MAP="$_tag_map_choice" ;;
esac
if [ ! -f "$MAP" ]; then
    echo "tag map not found: $MAP (TAG_MAP / maps/ACTIVE_MAP = '${_tag_map_choice}')" >&2
    exit 1
fi
MAP="$(cd "$(dirname "$MAP")" && pwd)/$(basename "$MAP")"
MAP_NAME="${_tag_map_choice:-v1}"
echo "floor-tag map: $MAP_NAME ($MAP)" >&2
unset _tag_map_root _tag_map_choice
