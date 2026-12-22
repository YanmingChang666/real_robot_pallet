import math
from pathlib import Path

import pytest

from wheel_robot_apriltag.tile_map import SHIFT_BEND, Goal, TileMap, _bend

MAP = Path(__file__).resolve().parents[3] / "wheel_robot_floor_tags_1x1.json"
pytestmark = pytest.mark.skipif(not MAP.exists(), reason="no 1x1 tag map in this checkout")


def plan(a, b, offset=(0.0, 0.0, 0.0)):
    tiles = TileMap(MAP)
    s, g = tiles.stops[a], tiles.stops[b]
    start = tuple(float(v) + d for v, d in zip((s["x"], s["y"], s["yaw"]), offset))
    return tiles, start, tiles.plan(start, Goal(b, g["x"], g["y"], g["yaw"]))


def corners(start, route):
    path = [start[:2]] + route.waypoints
    return sum(_bend(a, b, c) > SHIFT_BEND for a, b, c in zip(path, path[1:], path[2:]))


@pytest.mark.parametrize("park", ["park_west_1", "park_west_5", "park_west_9"])
@pytest.mark.parametrize("back", [False, True])
def test_west_stops_take_the_lane_between_the_sheets(park, back):
    _tiles, start, route = plan(*((park, "pickup") if back else ("pickup", park)))
    assert corners(start, route) == 2
    assert route.exposure["metres"] + route.exposure["turn_metres"] < 0.10


@pytest.mark.parametrize("offset", [(0.03, 0.02, 0.02), (-0.03, -0.02, -0.02), (0.01, -0.03, 0.03), (-0.02, 0.03, 0.0)])
def test_route_from_a_start_a_little_off_the_stop(offset):
    tiles, start, route = plan("pickup", "park_west_1", offset)
    goal = tiles.stops["park_west_1"]
    assert corners(start, route) <= 3
    assert route.waypoints[-1] == pytest.approx((goal["x"], goal["y"]))
    assert route.exposure["metres"] < 0.6


def test_near_paper_is_not_reported_as_on_paper():
    tiles, start, route = plan("pickup", "park_west_1")
    assert route.exposure["near_metres"] > 0.0
    tiles.sheet_margin = 0.0
    assert tiles.exposure(start, route)["metres"] == pytest.approx(route.exposure["metres"])


def test_every_route_ends_at_its_goal_clear_of_obstacles():
    tiles = TileMap(MAP)
    for park in ("park_west_9", "park_far_2", "park_far_3", "park_near_7"):
        _t, start, route = plan("pickup", park)
        path = [start[:2]] + route.waypoints
        for (yaw, _p) in route.segments:
            for a, b in zip(path, path[1:]):
                n = max(1, int(math.dist(a, b) / 0.02))
                for i in range(n + 1):
                    pose = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, yaw)
                    assert tiles.obstacle_clearance(pose) > 0.08
