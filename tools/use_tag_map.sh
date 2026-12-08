#!/usr/bin/env bash
# Choose the floor-tag map for every real-robot script (tile_nav_real, tile_view_real,
# preview_route_real, calibrate_d435). Switch only after the floor sheets match it.
#
#   tools/use_tag_map.sh          # show the current choice
#   tools/use_tag_map.sh v2       # wheels-off-paper layout (docs: layout_plan_1x1_v2_A4.pdf)
#   tools/use_tag_map.sh v1       # original layout
#
# TAG_MAP=v2 in front of one command overrides it for that run only.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FILE="$ROOT/maps/ACTIVE_MAP"
if [ -z "${1:-}" ]; then
    echo "active floor-tag map: $( [ -f "$FILE" ] && cat "$FILE" || echo "v1 (default)")"
    exit 0
fi
case "$1" in
    v1|v2) ;;
    *) [ -f "$1" ] || { echo "usage: tools/use_tag_map.sh [v1|v2|/path/map.json]" >&2; exit 2; } ;;
esac
if [ "$1" = v2 ]; then
    echo "v2 needs the floor re-taped first (page 2 of layout_plan_1x1_v2_A4.pdf in the sim repo's docs/apriltag_print)."
    read -r -p "Is the floor taped to v2 now? [y/N] " ok
    [ "$ok" = y ] || [ "$ok" = Y ] || { echo "unchanged"; exit 1; }
fi
echo "$1" > "$FILE"
echo "active floor-tag map: $1. Restart tile_nav_real / tile_view_real; run tools/calibrate_d435.sh check."
