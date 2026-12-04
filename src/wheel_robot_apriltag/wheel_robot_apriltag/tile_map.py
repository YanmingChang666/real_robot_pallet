"""The 1 x 1 tile cell: goals by name, chassis clearance, and axis-aligned routes.

Everything here reads the tag map written by ``floor_scene_1x1.py``
(``wheel_robot_floor_tags_1x1.json``), so it uses the cell's own frame: pallet
centre on the world origin, 6 x 6 tiles of 800 mm. It does not use
``pattern.py``, whose obstacles are still in the old 1200 x 1000 frame.

The drive loop (``navigate.AprilTagNavigate._drive``) slides along one world
axis at a time while holding the heading, and yaws only in place. ``plan``
returns exactly that: one or two segments of axis-aligned corner points, each
driven at one heading, with a yaw in place before each segment and at the goal.
"""

import heapq
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAP = ROOT / "wheel_robot_floor_tags_1x1.json"
COLUMNS = "ABCDEFGHIJ"


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class Goal:
    name: str
    x: float
    y: float
    yaw: float = None  # None keeps the heading the chassis arrives with


@dataclass
class Plan:
    """Segments ``[(yaw, [(x, y), ...]), ...]``: yaw in place to ``yaw`` where the
    chassis stands, then translate through the points at that heading. After
    the last segment, yaw in place to ``goal_yaw``."""

    segments: list
    goal_yaw: float
    notes: list = field(default_factory=list)

    @property
    def waypoints(self):
        return [p for _yaw, points in self.segments for p in points]

    @property
    def length(self):
        return sum(_length(points) for _yaw, points in self.segments)


class NoRoute(Exception):
    pass


# -- geometry -------------------------------------------------------------------------


def chassis_corners(pose, half):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = half
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


def _point_rect_distance(px, py, rect):
    x0, y0, x1, y1 = rect
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _point_obb_distance(px, py, pose, half):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * (px - x) + s * (py - y)
    ly = -s * (px - x) + c * (py - y)
    dx = max(abs(lx) - half[0], 0.0)
    dy = max(abs(ly) - half[1], 0.0)
    return math.hypot(dx, dy)


def _project(points, axis):
    values = [p[0] * axis[0] + p[1] * axis[1] for p in points]
    return min(values), max(values)


def footprint_gap(pose, half, rect):
    """Distance from the chassis rectangle at ``pose`` to an axis-aligned ``rect`` (x0, y0, x1, y1).

    Negative when they overlap (minus the smallest separating-axis overlap).
    """
    corners = chassis_corners(pose, half)
    rect_corners = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3])]
    yaw = pose[2]
    axes = [(1.0, 0.0), (0.0, 1.0), (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))]
    overlap = float("inf")
    for axis in axes:
        a0, a1 = _project(corners, axis)
        b0, b1 = _project(rect_corners, axis)
        if a1 < b0 or b1 < a0:
            overlap = None
            break
        overlap = min(overlap, min(a1, b1) - max(a0, b0))
    if overlap is not None:
        return -overlap
    gap = min(_point_rect_distance(px, py, rect) for px, py in corners)
    return min(gap, min(_point_obb_distance(px, py, pose, half) for px, py in rect_corners))


# -- map ---------------------------------------------------------------------------------


class TileMap:
    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_MAP
        meta = json.loads(self.path.read_text())
        self.meta = meta
        if "cell" not in meta or "tiles" not in meta["cell"]:
            raise ValueError(f"{self.path} has no tile cell; generate it with floor_scene_1x1.py")
        self.cell = meta["cell"]
        self.tags = {int(tag["id"]): tag for tag in meta["tags"]}
        self.cameras = meta["cameras"]
        tiles = self.cell["tiles"]
        self.tile = float(tiles["size"])
        self.count = tuple(int(v) for v in tiles["count"])
        self.origin = tuple(float(v) for v in tiles["origin"])
        self.floor = (
            self.origin[0],
            self.origin[1],
            self.origin[0] + self.count[0] * self.tile,
            self.origin[1] + self.count[1] * self.tile,
        )
        self.half = tuple(float(v) for v in self.cell["chassis_half"])
        ox, oy = self.cell["pallet_origin"]
        lx, ly = self.cell["pallet_footprint"]
        cx, cy, cw, ch = self.cell["carton_bounds"]
        sx, sy = self.cell["stand_xy"]
        sw, sh = self.cell["stand_size"][0], self.cell["stand_size"][1]
        self.obstacles = {
            "pallet": (ox, oy, ox + lx, oy + ly),
            "cartons": (cx, cy, cx + cw, cy + ch),
            "stand": (sx - sw / 2.0, sy - sh / 2.0, sx + sw / 2.0, sy + sh / 2.0),
        }
        self.stops = {stop["name"]: stop for stop in self.cell["stops"]}

    # -- names ----------------------------------------------------------------------

    def tile_name(self, x, y):
        col = int(math.floor((x - self.origin[0]) / self.tile))
        row = int(math.floor((y - self.origin[1]) / self.tile))
        if 0 <= col < self.count[0] and 0 <= row < self.count[1]:
            return f"{COLUMNS[col]}{row + 1}"
        return None

    def tile_center(self, name):
        match = re.fullmatch(r"([A-Za-z])(\d+)", name.strip())
        if not match:
            raise ValueError(f"not a tile name: {name!r}")
        col = COLUMNS.index(match.group(1).upper())
        row = int(match.group(2)) - 1
        if not (0 <= col < self.count[0] and 0 <= row < self.count[1]):
            raise ValueError(f"tile {name} is outside the {self.count[0]} x {self.count[1]} floor")
        return (self.origin[0] + (col + 0.5) * self.tile, self.origin[1] + (row + 0.5) * self.tile)

    def parse_goal(self, text):
        """Goal from text.

        * ``pickup``, ``park_west_1`` ...: a stacker stop (position and heading).
        * ``C2``: tile centre, heading unchanged. ``C2@90``: heading 90 degrees.
        * ``x,y`` or ``x,y,yaw_deg``: world metres (and degrees).
        """
        text = text.strip()
        if text in self.stops:
            stop = self.stops[text]
            return Goal(text, float(stop["x"]), float(stop["y"]), float(stop["yaw"]))
        yaw = None
        if "@" in text:
            text, yaw_text = text.split("@", 1)
            yaw = math.radians(float(yaw_text))
        if re.fullmatch(r"[A-Za-z]\d+", text.strip()):
            x, y = self.tile_center(text)
            return Goal(text.strip().upper() + ("" if yaw is None else f"@{math.degrees(yaw):.0f}"), x, y, yaw)
        parts = [p for p in re.split(r"[,\s]+", text.strip()) if p]
        if len(parts) in (2, 3):
            values = [float(p) for p in parts]
            if len(values) == 3:
                yaw = math.radians(values[2])
            return Goal(text.strip(), values[0], values[1], yaw)
        known = ", ".join(sorted(self.stops))
        raise ValueError(f"cannot read goal {text!r}: use a tile (C2, C2@90), x,y[,yaw_deg] or one of {known}")

    # -- clearance ----------------------------------------------------------------------

    def clearance(self, pose):
        """Smallest gap from the chassis to the pallet, cartons, stand or the floor edge (m)."""
        gaps = [footprint_gap(pose, self.half, rect) for rect in self.obstacles.values()]
        x0, y0, x1, y1 = self.floor
        for px, py in chassis_corners(pose, self.half):
            gaps.append(min(px - x0, x1 - px, py - y0, y1 - py))
        return min(gaps)

    def turn_clearance(self, x, y, start_yaw, end_yaw, step=math.radians(2.0)):
        """Smallest clearance while yawing in place the short way from ``start_yaw`` to ``end_yaw``."""
        delta = wrap(end_yaw - start_yaw)
        n = max(1, int(abs(delta) / step))
        return min(self.clearance((x, y, start_yaw + delta * i / n)) for i in range(n + 1))

    # -- routes --------------------------------------------------------------------------

    def plan(self, start, goal, margin=0.08, hard=0.01, turn_margin=0.012, resolution=0.05):
        """Axis-aligned route from ``start = (x, y, yaw)`` to ``goal`` (a :class:`Goal`).

        Translation keeps one heading. Cells closer than ``margin`` to anything
        cost ten times more, cells closer than ``hard`` are walls. The yaw in
        place happens at the goal if it clears ``turn_margin``, else at the start.
        """
        goal_yaw = start[2] if goal.yaw is None else goal.yaw
        if self.clearance((goal.x, goal.y, goal_yaw)) < hard:
            raise NoRoute(f"goal {goal.name} ({goal.x:.3f}, {goal.y:.3f}) puts the chassis on an obstacle")
        target = (goal.x, goal.y)
        options = []
        turns = abs(wrap(goal_yaw - start[2])) > 1e-3

        def route(a, b, yaw):
            points = self._grid_route(a, b, yaw, margin, hard, resolution)
            return [(a[0], a[1])] + points

        # Option 1: translate at the current heading, yaw at the goal.
        if not turns or self.turn_clearance(goal.x, goal.y, start[2], goal_yaw) >= turn_margin:
            try:
                options.append(Plan([(start[2], route(start, target, start[2])[1:])], goal_yaw))
            except NoRoute:
                pass
        # Option 2: yaw first where the chassis stands, then translate at the goal heading.
        if turns and self.turn_clearance(start[0], start[1], start[2], goal_yaw) >= turn_margin:
            try:
                options.append(Plan([(goal_yaw, route(start, target, goal_yaw)[1:])], goal_yaw))
            except NoRoute:
                pass
        # Option 3: neither end has room to yaw (a corner tile, a park): yaw at the
        # nearest open spot on the way (fewest extra metres), then finish at the goal heading.
        if turns and not options:
            for pivot in self._pivots(start, target, start[2], goal_yaw, hard, turn_margin):
                try:
                    first = route(start, pivot, start[2])[1:]
                    second = route(pivot, target, goal_yaw)[1:]
                except NoRoute:
                    continue
                options.append(Plan([(start[2], first), (goal_yaw, second)], goal_yaw, ["yaw on the way"]))
                if len(options) >= 3:
                    break
        if not options:
            raise NoRoute(
                f"no route to {goal.name}: the way is blocked, or the chassis has nowhere to yaw "
                f"with {turn_margin * 100:.1f} cm to spare"
            )
        return min(options, key=lambda p: _length([(start[0], start[1])] + p.waypoints))

    def _pivots(self, start, target, yaw_a, yaw_b, hard, turn_margin, step=0.2):
        """Open spots to yaw in place, fewest extra metres first."""
        x0, y0, x1, y1 = self.floor
        spots = []
        nx, ny = int((x1 - x0) / step), int((y1 - y0) / step)
        for i in range(1, nx):
            for j in range(1, ny):
                px, py = x0 + i * step, y0 + j * step
                detour = abs(px - start[0]) + abs(py - start[1]) + abs(target[0] - px) + abs(target[1] - py)
                spots.append((detour, px, py))
        spots.sort()
        for _detour, px, py in spots:
            if self.clearance((px, py, yaw_a)) < hard:
                continue
            if self.turn_clearance(px, py, yaw_a, yaw_b) >= turn_margin:
                yield (px, py)

    def _grid_route(self, start, target, yaw, margin, hard, resolution):
        # Grid lines every ``resolution`` plus one through the start and one
        # through the target, so both are exact nodes and no leg is a stub.
        xs = _axis_lines(self.floor[0], self.floor[2], resolution, (start[0], target[0]))
        ys = _axis_lines(self.floor[1], self.floor[3], resolution, (start[1], target[1]))
        si, sj = xs.index(start[0]), ys.index(start[1])
        ti, tj = xs.index(target[0]), ys.index(target[1])
        cost_cache = {}

        def node_cost(i, j):
            key = (i, j)
            if key not in cost_cache:
                if key == (si, sj):
                    cost_cache[key] = 1.0
                else:
                    gap = self.clearance((xs[i], ys[j], yaw))
                    cost_cache[key] = None if gap < hard else (10.0 if gap < margin else 1.0)
            return cost_cache[key]

        if node_cost(ti, tj) is None:
            raise NoRoute("the goal is blocked at this heading")
        moves = ((1, 0), (-1, 0), (0, 1), (0, -1))
        turn_cost = 0.30  # metres-equivalent per corner: prefer few, long legs
        best = {(si, sj, -1): 0.0}
        parent = {}
        heap = [(0.0, si, sj, -1)]
        end = None
        while heap:
            cost, i, j, d = heapq.heappop(heap)
            if cost > best.get((i, j, d), float("inf")):
                continue
            if (i, j) == (ti, tj):
                end = (i, j, d)
                break
            for k, (di, dj) in enumerate(moves):
                ni, nj = i + di, j + dj
                if not (0 <= ni < len(xs) and 0 <= nj < len(ys)):
                    continue
                step = node_cost(ni, nj)
                if step is None:
                    continue
                length = abs(xs[ni] - xs[i]) + abs(ys[nj] - ys[j])
                new = cost + step * length + (turn_cost if d not in (-1, k) else 0.0)
                state = (ni, nj, k)
                if new < best.get(state, float("inf")):
                    best[state] = new
                    parent[state] = (i, j, d)
                    heapq.heappush(heap, (new, ni, nj, k))
        if end is None:
            raise NoRoute("no free path at this heading")
        nodes = []
        state = end
        while state in parent:
            nodes.append(state[:2])
            state = parent[state]
        nodes.append((si, sj))
        nodes.reverse()
        points = _corners([(xs[i], ys[j]) for i, j in nodes])
        return points[1:] if len(points) > 1 else [(target[0], target[1])]


def _axis_lines(lo, hi, step, keep):
    """Sorted grid coordinates in ``[lo, hi]``: every ``step``, plus each value in ``keep``.

    Regular lines within 1 cm of a kept value are dropped, so no step is tiny.
    """
    values = [lo + k * step for k in range(int(math.floor((hi - lo) / step + 1e-9)) + 1)]
    values = [v for v in values if all(abs(v - k) >= 0.01 for k in keep)]
    values.extend(keep)
    return sorted(set(values))


def _corners(points):
    """Keep only the points where the direction changes (and the ends)."""
    clean = []
    for p in points:
        if clean and math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) < 1e-6:
            continue
        clean.append(p)
    if len(clean) <= 2:
        return clean
    out = [clean[0]]
    for prev, cur, nxt in zip(clean, clean[1:], clean[2:]):
        a = (cur[0] - prev[0], cur[1] - prev[1])
        b = (nxt[0] - cur[0], nxt[1] - cur[1])
        if abs(a[0] * b[1] - a[1] * b[0]) > 1e-9 or a[0] * b[0] + a[1] * b[1] < 0:
            out.append(cur)
    out.append(clean[-1])
    return out


def _length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
