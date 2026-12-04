"""Eleven boxes on each layer of the AprilTag pallet.

The drawing is 9 layers of 11 cartons, 1200 x 1000 mm on the pallet, with the
stack called out as 1080 mm tall. Each carton is 400 x 300 x 100 mm. A layer
is two edge rows of four and one middle row of three:

    far edge, 300 mm along the pallet length:  [ ][ ][ ][ ]
    middle,    400 mm along the pallet length: [  ][  ][  ]
    near edge, 300 mm along the pallet length: [ ][ ][ ][ ]

Neighbouring cartons keep a 20 mm gap so the last carton can still drop in.
The chassis bumper stays 100 mm outside the carton outline. Both axes then
hang past the 1200 x 1000 mm pallet, which is allowed.

The middle carton of the middle row is the 11th box. It sits on the pallet
centre, which is the same point the old 3x3 pattern could not reach with an
upright arm. It is placed last, with the same torso-pitch descent used for
the old 9th box. The other ten stay on the pallet as the pocket it drops into.

Nine layers of 100 mm cartons are 900 mm of product. The drawing's 1080 mm
matches that pile plus a 180 mm pallet. This cell keeps the existing 125 mm
pallet and 80 mm riser, because the arm cannot reach a deck sitting at
125 mm. The carton pattern itself is unchanged.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

from wheel_robot_stack.pattern import (
    CHASSIS_HALF,
    PALLET_FOOTPRINT,
    PALLET_ORIGIN,
    PALLET_TOP_Z,
    STAND_SIZE,
    STAND_TOP_Z,
    STAND_XY,
    ArmPlan,
    NoBasePose,
    _footprint_gap,
    base_is_clear,
    pickup_base,
    shoulder_world,
)


# Length, width, height. The 400 mm side lies along the pallet's long side
# for a middle-row carton, and along the short side for an edge-row carton.
BOX = (0.40, 0.30, 0.10)
LAYERS = 9
EDGE_COUNT = 4
MIDDLE_COUNT = 3
# Open space between neighbouring cartons. Without it the last carton has
# no room to come down between the ones already placed.
GAP = 0.02
# Bumper-to-carton clearance. The pallet edge is not the obstacle: the
# cartons hang past it.
CHASSIS_CLEARANCE = 0.10
# The chassis turns in place at the park and at the pickup. Clearance kept
# between its outline and the cartons or the stand while it swings.
TURN_MARGIN = 0.02
# Slot 7 (inner near cell, beside the stand) has no stop with 2 cm: turning
# from the pickup heading swings the rear corner past the stand's corner.
# Its best stop keeps 1.6 cm, so that one park is allowed down to 1.5 cm and
# the chassis must reach it within PARK_TURN_TOLERANCE before it turns.
TIGHT_TURN_MARGIN = 0.015
PARK_TURN_TOLERANCE = 0.01
# Base centre to the carton edge it faces: the bumper stays at least
# CHASSIS_CLEARANCE out, and moves further out only as far as the turn needs.
MIN_STANDOFF = CHASSIS_HALF[0] + CHASSIS_CLEARANCE
MAX_STANDOFF = MIN_STANDOFF + 0.12


@dataclass(frozen=True)
class Slot:
    """One carton pose. ``rotated`` swaps the 400 mm side onto the pallet's short axis."""

    index: int
    layer: int
    x: float
    y: float
    z: float
    rotated: bool
    center: bool = False
    role: str = ""

    @property
    def support_z(self):
        return PALLET_TOP_Z + self.layer * BOX[2]

    @property
    def yaw(self):
        """World yaw that puts the 400 mm side on the footprint's long axis.

        A carton picked from the stand already has its 400 mm side along world
        X, which is the middle-row orientation. Edge rows need a quarter turn.
        """
        return math.pi / 2.0 if self.rotated else 0.0


def box_size(slot):
    """Axis-aligned extent (x, y, z) of a carton in ``slot``."""
    if slot.rotated:
        return (BOX[1], BOX[0], BOX[2])
    return BOX


def _pattern_rows():
    """Row centres in pallet coordinates, origin at the pallet's min corner.

    Both rows are centered on the pallet. The edge pitch is 300 mm plus the
    gap; the middle pitch is 400 mm plus the gap. Y grows from the near edge
    toward the far edge.
    """
    half_x = PALLET_FOOTPRINT[0] / 2.0
    half_y = PALLET_FOOTPRINT[1] / 2.0
    edge_pitch = BOX[1] + GAP
    middle_pitch = BOX[0] + GAP
    edge_x = tuple(half_x + (index - 1.5) * edge_pitch for index in range(EDGE_COUNT))
    middle_x = tuple(half_x + (index - 1) * middle_pitch for index in range(MIDDLE_COUNT))
    row_pitch = BOX[0] / 2.0 + GAP + BOX[1] / 2.0
    south = half_y - row_pitch
    middle = half_y
    north = half_y + row_pitch
    return edge_x, middle_x, south, middle, north


def layer_slots(layer):
    """Eleven slots, far edge first, and the centre carton last.

    The arm works from the near side of the pallet. The far row is finished
    before the near row, then the two middle cartons beside the centre, then
    the centre itself. That centre is number 11 in the layer.
    """
    level = int(layer)
    if level < 0 or level >= LAYERS:
        raise ValueError(f"layer {layer} is outside 0..{LAYERS - 1}")
    edge_x, middle_x, south, middle, north = _pattern_rows()
    origin_x, origin_y = PALLET_ORIGIN
    z = PALLET_TOP_Z + (level + 0.5) * BOX[2]

    def at(local_x, local_y, rotated, center, role):
        return (origin_x + local_x, origin_y + local_y, z, rotated, center, role)

    specs = []
    for local_x in edge_x:
        specs.append(at(local_x, north, True, False, "far"))
    for local_x in edge_x:
        specs.append(at(local_x, south, True, False, "near"))
    for index, local_x in enumerate(middle_x):
        if index == len(middle_x) // 2:
            continue
        specs.append(at(local_x, middle, False, False, "middle"))
    specs.append(at(middle_x[len(middle_x) // 2], middle, False, True, "center"))
    base = level * (EDGE_COUNT * 2 + MIDDLE_COUNT)
    return tuple(
        Slot(base + index, level, x, y, z, rotated, center, role)
        for index, (x, y, z, rotated, center, role) in enumerate(specs)
    )


def all_slots():
    """9 layers, 11 cartons each, 99 in total."""
    return tuple(slot for level in range(LAYERS) for slot in layer_slots(level))


def ring_slots(layer=0):
    """The ten cartons that form the pocket around the centre."""
    return tuple(slot for slot in layer_slots(layer) if not slot.center)


def carton_bounds(layer=0):
    """Axis-aligned outline of one layer, as (x, y, width, height)."""
    slots = layer_slots(layer)
    xs, ys = [], []
    for slot in slots:
        sx, sy, _sz = box_size(slot)
        xs.extend((slot.x - sx / 2.0, slot.x + sx / 2.0))
        ys.extend((slot.y - sy / 2.0, slot.y + sy / 2.0))
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def chassis_clear_of_cartons(base, clearance=CHASSIS_CLEARANCE):
    """True when the bumper is at least ``clearance`` metres from every carton edge."""
    return _footprint_gap(base, carton_bounds(), CHASSIS_HALF) >= clearance - 1.0e-9


def center_slot(layer=0):
    """The 11th carton, in the middle of the middle row."""
    found = [slot for slot in layer_slots(layer) if slot.center]
    if len(found) != 1:
        raise RuntimeError(f"layer {layer} does not have one centre carton")
    return found[0]


def pickup_center():
    """Stand carton with the 400 mm side along world X, matching the centre slot."""
    from wheel_robot_stack.pattern import PICKUP_XY

    return (PICKUP_XY[0], PICKUP_XY[1], STAND_TOP_Z + BOX[2] / 2.0)


def spawn_center():
    x, y, z = pickup_center()
    return (x, y, z + 0.001)


@lru_cache(maxsize=None)
def _closest_park(x, y):
    """Closest chassis pose that stays off the pallet, same search as the 9th box."""
    yaws = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)
    waists = (-1.0, -0.5, 0.0, 0.5, 1.0)
    best = None
    for arm in ("left", "right"):
        for yaw in yaws:
            for waist in waists:
                for ix in range(-24, 25):
                    for iy in range(-24, 25):
                        base = (x + ix * 0.05, y + iy * 0.05, yaw)
                        if not base_is_clear(base) or not chassis_clear_of_cartons(base):
                            continue
                        sx, sy = shoulder_world(base, arm, waist)
                        distance = math.hypot(x - sx, y - sy)
                        if best is None or distance < best[0]:
                            best = (distance, ArmPlan(arm, base, waist, distance))
    if best is None:
        raise NoBasePose("no chassis pose can stop for the middle carton")
    return best[1]


# Inward heading for a chassis parked outside each edge of the carton outline.
# Ties go to the first edge listed, so the centre (equally far from the near
# and far edges) is placed from the near side, the side the pickup is on.
_EDGE_HEADINGS = (
    ("near", math.pi / 2.0),
    ("west", 0.0),
    ("east", math.pi),
    ("far", -math.pi / 2.0),
)


def nearest_edge(slot):
    """Edge of the carton outline closest to the slot, and the inward heading."""
    x0, y0, width, height = carton_bounds(slot.layer)
    distances = {
        "near": slot.y - y0,
        "west": slot.x - x0,
        "east": x0 + width - slot.x,
        "far": y0 + height - slot.y,
    }
    best = None
    for name, heading in _EDGE_HEADINGS:
        # 1 mm tolerance so rounding cannot flip a tie away from the near side.
        if best is None or distances[name] < best[2] - 1e-3:
            best = (name, heading, distances[name])
    return best


def _park_at(slot, name, heading, standoff):
    x0, y0, width, height = carton_bounds(slot.layer)
    if name == "near":
        return (slot.x, y0 - standoff, heading)
    if name == "far":
        return (slot.x, y0 + height + standoff, heading)
    if name == "west":
        return (x0 - standoff, slot.y, heading)
    return (x0 + width + standoff, slot.y, heading)


@lru_cache(maxsize=None)
def _edge_base(layer, x, y, index):
    slot = next(item for item in layer_slots(layer) if item.index == index)
    name, heading, _depth = nearest_edge(slot)
    start = pickup_base()[2]
    best = None
    steps = int(round((MAX_STANDOFF - MIN_STANDOFF) / 0.0025))
    for i in range(steps + 1):
        base = _park_at(slot, name, heading, MIN_STANDOFF + i * 0.0025)
        if not base_is_clear(base) or not chassis_clear_of_cartons(base):
            continue
        gap = turn_gap(base, start, layer)
        if gap >= TURN_MARGIN:
            return base, gap
        if best is None or gap > best[1]:
            best = (base, gap)
    if best is not None and best[1] >= TIGHT_TURN_MARGIN:
        return best
    raise NoBasePose(
        f"slot {index}: no stop outside the {name} edge lets the chassis turn in place "
        f"(best gap {0.0 if best is None else best[1] * 100:.1f} cm)"
    )


def edge_park(slot, arm="left"):
    """Park just outside the nearest carton edge, nose (+X) square to the cell.

    The base centre sits on the perpendicular from the cell to that edge, as
    close as the 10 cm bumper rule and an in-place turn from the pickup
    heading allow, so the chassis faces the cell head-on.
    """
    base, _gap = _edge_base(slot.layer, round(slot.x, 4), round(slot.y, 4), slot.index)
    sx, sy = shoulder_world(base, arm, 0.0)
    return ArmPlan(arm, base, 0.0, math.hypot(slot.x - sx, slot.y - sy))


def park_turn_gap(slot):
    """Clearance the turn at this slot's park keeps, for logs and tests."""
    return _edge_base(slot.layer, round(slot.x, 4), round(slot.y, 4), slot.index)[1]


def _point_rect_gap(px, py, rect):
    """Distance from a point to an axis-aligned rectangle (x, y, w, h); 0 inside."""
    rx, ry, rw, rh = rect
    dx = max(rx - px, 0.0, px - (rx + rw))
    dy = max(ry - py, 0.0, py - (ry + rh))
    return math.hypot(dx, dy)


def _outline_points(x, y, yaw, step=0.01):
    """Points along the chassis outline at one heading."""
    hx, hy = CHASSIS_HALF
    c, s = math.cos(yaw), math.sin(yaw)
    corners = ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        count = max(1, int(math.hypot(bx - ax, by - ay) / step))
        for i in range(count):
            lx = ax + (bx - ax) * i / count
            ly = ay + (by - ay) * i / count
            yield x + c * lx - s * ly, y + s * lx + c * ly


def _turn_sweep(start_yaw, end_yaw, step=math.radians(2.0)):
    """Headings the chassis passes through on the short way between two yaws."""
    delta = math.atan2(math.sin(end_yaw - start_yaw), math.cos(end_yaw - start_yaw))
    count = max(1, int(abs(delta) / step))
    return [start_yaw + delta * i / count for i in range(count + 1)]


def turn_gap(base, start_yaw, layer=0):
    """Smallest bumper gap to the cartons or the stand while the chassis turns
    in place at ``base`` from ``start_yaw`` to ``base[2]``."""
    rects = (carton_bounds(layer), _stand_rect())
    return min(
        _point_rect_gap(px, py, rect)
        for yaw in _turn_sweep(start_yaw, base[2])
        for px, py in _outline_points(base[0], base[1], yaw)
        for rect in rects
    )


def _stand_rect():
    return (
        STAND_XY[0] - STAND_SIZE[0] / 2.0,
        STAND_XY[1] - STAND_SIZE[1] / 2.0,
        STAND_SIZE[0],
        STAND_SIZE[1],
    )


def turn_is_clear(base, start_yaw=None, layer=0, margin=TURN_MARGIN):
    """True when turning in place at ``base`` keeps ``margin`` to the cartons
    and the stand. The chassis arrives with the pickup heading, because it
    leaves the stand facing the box and translates without turning."""
    if start_yaw is None:
        start_yaw = pickup_base()[2]
    return turn_gap(base, start_yaw, layer) >= margin - 1e-9


@lru_cache(maxsize=None)
def pickup_turn_point():
    """Where the chassis turns to face the box before the last straight move.

    It comes back with whatever heading it parked at. Turning at the pickup
    stop itself swings a corner into the stand, so the turn happens on the
    same line, as little further back as clears every arrival heading, and
    the chassis then translates straight in.
    """
    x, y, yaw = pickup_base()
    arrivals = (math.pi / 2.0, -math.pi / 2.0, math.pi)
    for back in range(0, 41):
        point = (x - back * 0.005, y, yaw)
        if all(turn_gap(point, heading) >= TURN_MARGIN for heading in arrivals):
            return point[:2]
    raise NoBasePose("no point behind the pickup lets the chassis turn to face the box")


def stack_plan(start=0, count=0):
    """Every slot from ``start`` with its edge park, layer by layer."""
    slots = [slot for slot in all_slots() if slot.index >= int(start)]
    if count > 0:
        slots = slots[: int(count)]
    return [(slot, edge_park(slot)) for slot in slots]


def center_plan(layer=0):
    """Centre slot and the closest legal park.

    The park is the same kind of search the 3x3 centre uses: the chassis stays
    off the pallet and the stand, and the nearer shoulder wins. The place
    itself is not an upright reach. The torso pitches and the cup descends
    from 18 cm above the carton, in 6 cm steps, and lets go only after the
    measured carton is level and still.
    """
    slot = center_slot(layer)
    return slot, _closest_park(round(slot.x, 4), round(slot.y, 4))


def format_plan():
    """One-layer listing plus the centre park. Upper layers repeat the same XY."""
    slot, plan = center_plan(0)
    lines = [
        "layer pattern: 4 far + 4 near + 2 middle sides + 1 centre = 11",
        f"carton {BOX[0]:.2f} x {BOX[1]:.2f} x {BOX[2]:.2f} m, {LAYERS} layers, {len(all_slots())} cartons",
        f"gap {GAP * 1000:.0f} mm between cartons, chassis bumper {CHASSIS_CLEARANCE * 1000:.0f} mm outside the stack",
        "place the far row, then the near row, then the middle sides, then the centre",
        "the centre uses the 9th-box descent: torso pitch, 18 cm approach, measured release",
    ]
    for item in layer_slots(0):
        size = box_size(item)
        lines.append(
            f"  {item.index + 1:2d} {item.role:6s} "
            f"({item.x:.3f}, {item.y:.3f}, {item.z:.3f}) "
            f"footprint {size[0]:.2f} x {size[1]:.2f} yaw {math.degrees(item.yaw):.0f}"
        )
    lines.append(
        f"centre park {plan.arm} arm at ({plan.base[0]:.3f}, {plan.base[1]:.3f}, yaw {plan.base[2]:.2f}), "
        f"shoulder {plan.distance:.2f} m from ({slot.x:.3f}, {slot.y:.3f})"
    )
    return "\n".join(lines)


def main():
    print(format_plan())


if __name__ == "__main__":
    main()
