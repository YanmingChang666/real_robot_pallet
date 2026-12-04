"""Place stops for the palletizing chassis.

Each pallet stop sits outside the pallet face nearest that slot. After the
chassis arrives it yaws until +X points straight through the slot, square to
that face. The pickup stop yaws until +X points straight at the box. The
route between stops changes only world x or only world y, then spins at the stop.
"""

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

from wheel_robot_stack.pattern import (
    BASE_HALF,
    BASE_MARGIN,
    NoBasePose,
    PALLET_FOOTPRINT,
    PALLET_ORIGIN,
    _keep_out_rects,
    _segment_clear,
    all_slots,
    base_is_clear,
    pick_plan,
    pickup_center,
)


@dataclass(frozen=True)
class Stop:
    """One chassis stop. ``yaw`` is the heading after the final spin."""

    name: str
    x: float
    y: float
    yaw: float
    slot: int
    layer: int


def face_toward(x, y, target_x, target_y):
    """Yaw that points chassis +X straight at a world point."""
    return math.atan2(target_y - y, target_x - x)


def face_pallet(x, y):
    """Yaw that points chassis +X at the pallet centre."""
    from wheel_robot_stack.pattern import pallet_center

    center_x, center_y, _height = pallet_center()
    return face_toward(x, y, center_x, center_y)


def face_pickup(x, y):
    """Yaw that points chassis +X at the pickup box."""
    target_x, target_y, _height = pickup_center()
    return face_toward(x, y, target_x, target_y)


def _spin_clear(x, y, start, goal):
    delta = math.atan2(math.sin(goal - start), math.cos(goal - start))
    steps = 12
    for index in range(steps + 1):
        if not base_is_clear((x, y, start + delta * index / steps)):
            return False
    return True


def _pallet_faces(slot_x, slot_y):
    """Pallet faces nearest the slot first.

    Each item is ``(outward_x, outward_y, yaw, edge_x, edge_y)``. ``yaw``
    points chassis +X back through the slot, square to that face.
    """
    origin_x, origin_y = PALLET_ORIGIN
    width, height = PALLET_FOOTPRINT
    south = slot_y - origin_y
    north = origin_y + height - slot_y
    west = slot_x - origin_x
    east = origin_x + width - slot_x
    faces = (
        (south, 0.0, -1.0, math.pi / 2.0, slot_x, origin_y),
        (north, 0.0, 1.0, -math.pi / 2.0, slot_x, origin_y + height),
        (west, -1.0, 0.0, 0.0, origin_x, slot_y),
        (east, 1.0, 0.0, math.pi, origin_x + width, slot_y),
    )
    return tuple(
        (nx, ny, yaw, edge_x, edge_y)
        for _distance, nx, ny, yaw, edge_x, edge_y in sorted(faces)
    )


@lru_cache(maxsize=None)
def place_pose(slot_x, slot_y):
    """``(x, y, yaw)`` square to the slot, +X pointing straight at it.

    The chassis parks outside the nearest pallet face, on the line through
    the slot, and only where it can spin from yaw 0 into that heading.
    """
    slot_x, slot_y = float(slot_x), float(slot_y)
    for outward_x, outward_y, yaw, edge_x, edge_y in _pallet_faces(slot_x, slot_y):
        for step in range(0, 24):
            # 0.35 m is the chassis diagonal. The spin has to stay off the pallet
            # even if the wheels scrub a few centimetres inward.
            gap = 0.56 + 0.04 * step
            x = edge_x + outward_x * gap
            y = edge_y + outward_y * gap
            if base_is_clear((x, y, yaw)) and _spin_clear(x, y, 0.0, yaw):
                return (x, y, yaw)
    raise NoBasePose(
        f"No square parking pose beside slot ({slot_x:.3f}, {slot_y:.3f})"
    )


def pickup_pose():
    """Park at the pickup and point +X at the box."""
    station = pick_plan("left").base
    return (station[0], station[1], face_pickup(station[0], station[1]))


def tour(count=18):
    """Place stops and the return to the pickup, in drive order.

    Slots are visited far row first, left to right, two boxes to a trip.
    The order is geometric. It does not search obstacle routes; that search
    took about 18 s and the parked pose comes from ``place_pose`` anyway.
    Every trip ends back at the pickup, facing the stand.
    """
    station = pickup_pose()
    chosen = [slot for slot in all_slots() if slot.index < int(count)]
    by_layer = {}
    for slot in chosen:
        by_layer.setdefault(slot.layer, []).append(slot)
    stops = []
    for layer in sorted(by_layer):
        group = sorted(by_layer[layer], key=lambda slot: (-slot.y, slot.x))
        for start in range(0, len(group), 2):
            for slot in group[start:start + 2]:
                x, y, yaw = place_pose(slot.x, slot.y)
                stops.append(
                    Stop(
                        name=f"L{slot.layer + 1}_{slot.index}",
                        x=x,
                        y=y,
                        yaw=yaw,
                        slot=slot.index,
                        layer=slot.layer,
                    )
                )
            stops.append(
                Stop(
                    name="pickup",
                    x=station[0],
                    y=station[1],
                    yaw=station[2],
                    slot=-1,
                    layer=-1,
                )
            )
    return stops


def coarse_approach(stop, standoff=0.45):
    """A Nav2 goal short of ``stop``, on the side the chassis is facing away from.

    The precise pose stays in front of this point, so the map goal only has
    to get the robot near the pallet. AprilTag closes the last half metre.
    """
    return (
        stop.x - standoff * math.cos(stop.yaw),
        stop.y - standoff * math.sin(stop.yaw),
        stop.yaw,
    )


def _shares_axis(a, b):
    return abs(a[0] - b[0]) <= 1.0e-4 or abs(a[1] - b[1]) <= 1.0e-4


def _axis_lines(start, goal):
    """X and y coordinates of an axis-aligned grid around the pallet and stand."""
    pad = max(BASE_HALF) + BASE_MARGIN + 0.06
    xs = [start[0], goal[0]]
    ys = [start[1], goal[1]]
    for rect_x, rect_y, width, height in _keep_out_rects():
        xs.extend((rect_x - pad, rect_x + width + pad))
        ys.extend((rect_y - pad, rect_y + height + pad))
    def unique(values):
        found = []
        for value in sorted(float(item) for item in values):
            if not found or abs(value - found[-1]) > 1.0e-4:
                found.append(value)
        return found
    return unique(xs), unique(ys)


def _compress_axis(points):
    """Drop corners that do not change direction."""
    if len(points) <= 2:
        return list(points)
    kept = [points[0]]
    for point in points[1:]:
        if len(kept) >= 2:
            first, second = kept[-2], kept[-1]
            same_x = abs(first[0] - second[0]) <= 1.0e-4 and abs(second[0] - point[0]) <= 1.0e-4
            same_y = abs(first[1] - second[1]) <= 1.0e-4 and abs(second[1] - point[1]) <= 1.0e-4
            # Only drop the corner when the combined straight segment is still
            # clear. A retreat out of the pallet is not permission to drive back in.
            if (same_x or same_y) and _segment_clear(first, point):
                kept[-1] = point
                continue
        kept.append(point)
    return kept


def axis_route(start, goal):
    """Waypoints from ``start`` to ``goal`` xy that change only one axis.

    Every point keeps ``start``'s yaw. The chassis does not turn on the way.
    ``start`` itself is not included.
    """
    yaw = float(start[2])
    start = (float(start[0]), float(start[1]), yaw)
    goal = (float(goal[0]), float(goal[1]), yaw)
    if math.hypot(goal[0] - start[0], goal[1] - start[1]) <= 1.0e-4:
        return []
    if _shares_axis(start, goal) and _segment_clear(start, goal):
        return [goal]
    xs, ys = _axis_lines(start, goal)
    nodes = [(x, y, yaw) for y in ys for x in xs]
    index = {}
    for number, point in enumerate(nodes):
        index[(round(point[0], 4), round(point[1], 4))] = number
    start_at = index[(round(start[0], 4), round(start[1], 4))]
    goal_at = index[(round(goal[0], 4), round(goal[1], 4))]
    neighbors = [[] for _ in nodes]
    def link(left, right):
        if left == right:
            return
        step = math.hypot(nodes[right][0] - nodes[left][0], nodes[right][1] - nodes[left][1])
        # Clearance is not symmetric: backing away from the pallet can be
        # allowed while the opposite direction drives into it.
        if _segment_clear(nodes[left], nodes[right]):
            neighbors[left].append((right, step))
        if _segment_clear(nodes[right], nodes[left]):
            neighbors[right].append((left, step))
    for y in ys:
        row = [index[(round(x, 4), round(y, 4))] for x in xs]
        for left, right in zip(row, row[1:]):
            link(left, right)
    for x in xs:
        column = [index[(round(x, 4), round(y, 4))] for y in ys]
        for left, right in zip(column, column[1:]):
            link(left, right)
    def heading(left, right):
        if abs(nodes[right][0] - nodes[left][0]) >= abs(nodes[right][1] - nodes[left][1]):
            return 0 if nodes[right][0] >= nodes[left][0] else 1
        return 2 if nodes[right][1] >= nodes[left][1] else 3

    # State is (node, arrival direction). Direction -1 is the start, before
    # any move. The opposite direction is never expanded, so a leg cannot
    # go out and come back along the same line.
    distance = {}
    previous = {}
    distance[(start_at, -1)] = 0.0
    pending = [(0.0, start_at, -1)]
    arrived = None
    while pending:
        cost, current, direction = heapq.heappop(pending)
        if cost > distance.get((current, direction), float("inf")):
            continue
        if current == goal_at:
            arrived = (current, direction)
            break
        for nxt, step in neighbors[current]:
            nxt_dir = heading(current, nxt)
            if direction != -1 and nxt_dir == direction ^ 1:
                continue
            candidate = cost + step
            state = (nxt, nxt_dir)
            if candidate < distance.get(state, float("inf")):
                distance[state] = candidate
                previous[state] = (current, direction)
                heapq.heappush(pending, (candidate, nxt, nxt_dir))
    if arrived is None:
        raise NoBasePose(
            f"No axis-aligned route: ({start[0]:.2f}, {start[1]:.2f}) -> ({goal[0]:.2f}, {goal[1]:.2f})"
        )
    path = []
    cursor = arrived
    while cursor is not None:
        path.append(nodes[cursor[0]])
        cursor = previous.get(cursor)
    path.reverse()
    return _compress_axis(path)[1:]


def translate_leg(start, stop):
    """Axis-aligned waypoints from ``start`` to ``stop`` xy, excluding ``start``.

    Each step changes only world x or only world y. The heading stays at
    ``start``'s yaw, and the chassis does not spin until it is on the stop.
    """
    travel = (float(stop.x), float(stop.y), float(start[2]))
    return axis_route(tuple(start), travel)
