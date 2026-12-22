"""The 1 x 1 tile cell: goals by name, chassis clearance, and axis-aligned routes.

Everything here reads the tag map written by ``floor_scene_1x1.py``
(``wheel_robot_floor_tags_1x1.json``), so it uses the cell's own frame: pallet
centre on the world origin, 6 x 6 tiles of 800 mm. It does not use
``pattern.py``, whose obstacles are still in the old 1200 x 1000 frame.

The drive loop (``navigate.AprilTagNavigate._drive``) slides along one world
axis at a time while holding the heading, and yaws only in place. ``plan``
returns exactly that: one or two segments of axis-aligned corner points, each
driven at one heading, with a yaw in place before each segment and at the goal.

Paper on the floor: every floor tag is an A4 sheet in its tile corner. With
``avoid_sheets`` the planner keeps the four wheels off the sheets where it
can: grid nodes that put a wheel's contact circle (``wheel_contact`` +
``sheet_margin`` from a sheet edge) on paper cost more, it tries every
heading for the drive (lanes between the sheets open up only for some), and
it scores routes by length + turning + metres of wheel on paper (turning in
place scrubs the paper, so those arcs count too). ``Plan.exposure`` says how
much is left and where.
"""

import heapq
import json
import numpy as np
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
    request: str = None  # the goal text as received, echoed in nav_status
    id: str = None  # the sender's id for this goal, echoed in nav_status
    listed: bool = False  # came from the ``goals`` parameter (counts toward "done")


@dataclass
class Plan:
    """Segments ``[(yaw, [(x, y), ...]), ...]``: yaw in place to ``yaw`` where the
    chassis stands, then translate through the points at that heading. After
    the last segment, yaw in place to ``goal_yaw``."""

    segments: list
    goal_yaw: float
    notes: list = field(default_factory=list)
    exposure: dict = field(default_factory=dict)  # wheel-on-paper report (TileMap.exposure)

    @property
    def waypoints(self):
        return [p for _yaw, points in self.segments for p in points]

    @property
    def length(self):
        return sum(_length(points) for _yaw, points in self.segments)


class NoRoute(Exception):
    pass


try:  # wheel module positions (x, y) in base_link, shared with the swerve controller
    from wheel_robot_nav.kinematics import MODULES as _MODULES

    WHEEL_OFFSETS = tuple((float(m[2]), float(m[3])) for m in _MODULES)
except ImportError:  # running outside ROS
    WHEEL_OFFSETS = ((0.23, 0.218), (0.23, -0.218), (-0.23, -0.218), (-0.23, 0.218))
WHEEL_TURN_RADIUS = math.hypot(*WHEEL_OFFSETS[0])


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
        # Floor sheets (paper) the wheels should not roll over.
        sheet_w, sheet_h = (float(v) for v in tiles.get("sheet", (0.210, 0.297)))
        self.sheet_ids = []
        rects = []
        for tag in self.tags.values():
            if "sheet_corner" in tag:
                left, top = (float(v) for v in tag["sheet_corner"])
                self.sheet_ids.append(int(tag["id"]))
                rects.append((left, top - sheet_h, left + sheet_w, top))
        self.sheets = np.array(rects, float).reshape(-1, 4)
        self.wheel_offsets = np.array(WHEEL_OFFSETS, float)
        self.wheel_contact = 0.05  # m, tire contact (any steer angle) around the wheel centre
        self.sheet_margin = 0.03  # m kept between that contact and a sheet edge
        self.avoid_sheets = True
        # A wheel inside sheet_margin but not on the paper costs up to this share of one on it.
        # Not the full price: the lanes between the sheets leave 1.5-2 cm a side, and then
        # looked as bad as driving on the paper itself.
        self.near_paper = 0.15
        self.corner_cost = 0.50  # m-equivalent per route corner: few, long legs
        # Metres-equivalent per metre driven with no floor tag in view (score); 0 turns it off.
        self.blind_cost = 5.0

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
        col = COLUMNS.find(match.group(1).upper())
        row = int(match.group(2)) - 1
        if col < 0:
            raise ValueError(f"tile {name} is outside the {self.count[0]} x {self.count[1]} floor")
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

    def obstacle_clearance(self, pose):
        """Smallest gap from the chassis to the pallet, cartons or stand (m)."""
        return min(footprint_gap(pose, self.half, rect) for rect in self.obstacles.values())

    def floor_clearance(self, pose):
        """Smallest gap from a chassis corner to the mapped floor edge (m). Negative when outside."""
        x0, y0, x1, y1 = self.floor
        return min(min(px - x0, x1 - px, py - y0, y1 - py) for px, py in chassis_corners(pose, self.half))

    def clearance(self, pose):
        """Smallest gap from the chassis to the pallet, cartons, stand or the floor edge (m)."""
        return min(self.obstacle_clearance(pose), self.floor_clearance(pose))

    def turn_clearance(self, x, y, start_yaw, end_yaw, step=math.radians(2.0), obstacles_only=False):
        """Smallest clearance while yawing in place the short way from ``start_yaw`` to ``end_yaw``.

        ``obstacles_only`` ignores the mapped floor edge, so a chassis that is
        already past the tiles can still turn and drive back in.
        """
        delta = wrap(end_yaw - start_yaw)
        n = max(1, int(abs(delta) / step))
        measure = self.obstacle_clearance if obstacles_only else self.clearance
        return min(measure((x, y, start_yaw + delta * i / n)) for i in range(n + 1))

    # -- paper ---------------------------------------------------------------------------

    def wheel_points(self, pose):
        """World xy of the four wheel centres, shape (4, 2)."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        R = np.array([[c, -s], [s, c]])
        return self.wheel_offsets @ R.T + np.array(pose[:2], float)

    def _sheet_distance(self, points):
        """Distance from each point (N, 2) to each sheet (M): shape (N, M)."""
        if not len(self.sheets):
            return np.full((len(points), 0), np.inf)
        p = np.asarray(points, float)[:, None, :]
        lo = self.sheets[None, :, :2]
        hi = self.sheets[None, :, 2:]
        d = np.maximum(np.maximum(lo - p, 0.0), p - hi)
        return np.hypot(d[..., 0], d[..., 1])

    def wheels_on_sheets(self, pose, margin=None):
        """``[(wheel index, sheet id)]`` of wheels whose contact (+ margin) touches a sheet.

        ``margin=0`` asks whether the tire actually touches the paper.
        """
        reach = self.wheel_contact + (self.sheet_margin if margin is None else margin)
        d = self._sheet_distance(self.wheel_points(pose))
        return [(int(w), self.sheet_ids[int(k)]) for w, k in zip(*np.nonzero(d < reach))]

    def exposure(self, start, plan, step=0.01):
        """Wheel travel on paper along ``plan`` from ``start``.

        ``{"metres": float, "turn_metres": float, "near_metres": float, "sheets": [ids],
        "tracks": [((x0, y0), (x1, y1), sheet_id)]}``, ``tracks`` being the stretches of wheel
        path where the tire touches paper. ``near_metres``: off the paper but inside
        ``sheet_margin``, each metre weighted 0 (at the margin) to 1 (at the sheet edge).
        """
        reach = self.wheel_contact
        samples = []  # (wheel xy (4, 2), metres per wheel, turning)

        def translate(a, b, yaw):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(length / step))
            for i in range(n + 1):
                t = i / n
                samples.append((self.wheel_points((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, yaw)), length / (n + 1), False))

        def turn(at, a, b):
            delta = wrap(b - a)
            if abs(delta) < 1e-3:
                return
            n = max(1, int(abs(delta) * WHEEL_TURN_RADIUS / step))
            for i in range(n + 1):
                samples.append((self.wheel_points((at[0], at[1], a + delta * i / n)), abs(delta) * WHEEL_TURN_RADIUS / (n + 1), True))
            samples.append(None)  # break the tracks between turning and driving

        here, heading = (start[0], start[1]), start[2]
        for yaw, points in plan.segments:
            turn(here, heading, yaw)
            heading = yaw
            for point in points:
                translate(here, point, heading)
                samples.append(None)
                here = point
        turn(here, heading, plan.goal_yaw)
        metres = turn_metres = near_metres = 0.0
        touched = set()
        tracks = []
        open_track = [None] * len(self.wheel_offsets)
        for sample in samples + [None]:
            if sample is None:
                for w, track in enumerate(open_track):
                    if track:
                        tracks.append(track)
                open_track = [None] * len(self.wheel_offsets)
                continue
            points, metres_each, turning = sample
            d = self._sheet_distance(points)
            for w in range(len(points)):
                k = int(np.argmin(d[w])) if d.shape[1] else -1
                on = k >= 0 and d[w, k] < reach
                if k >= 0 and not on and self.sheet_margin > 0.0:
                    near_metres += metres_each * max(0.0, 1.0 - (d[w, k] - reach) / self.sheet_margin)
                if on:
                    sheet = self.sheet_ids[k]
                    touched.add(sheet)
                    if turning:
                        turn_metres += metres_each
                    else:
                        metres += metres_each
                    xy = (float(points[w, 0]), float(points[w, 1]))
                    if open_track[w] and open_track[w][2] == sheet:
                        open_track[w] = (open_track[w][0], xy, sheet)
                    else:
                        if open_track[w]:
                            tracks.append(open_track[w])
                        open_track[w] = (xy, xy, sheet)
                elif open_track[w]:
                    tracks.append(open_track[w])
                    open_track[w] = None
        return {"metres": metres, "turn_metres": turn_metres, "near_metres": near_metres,
                "sheets": sorted(touched), "tracks": tracks}

    # -- routes --------------------------------------------------------------------------

    def plan(self, start, goal, margin=0.08, hard=0.01, turn_margin=0.012, resolution=0.05):
        """Axis-aligned route from ``start = (x, y, yaw)`` to ``goal`` (a :class:`Goal`).

        Translation keeps one heading. Cells closer than ``margin`` to an
        obstacle or the floor edge cost ten times more. Cells closer than
        ``hard`` to the pallet, cartons or stand are walls. The mapped floor
        edge is not a wall: a pose past the tiles stays drivable and is only
        made expensive, so the route comes back inside instead of failing.
        The yaw in place happens at the goal if it clears ``turn_margin``,
        else at the start.
        """
        free_goal_yaw = goal.yaw is None
        goal_yaw = start[2] if free_goal_yaw else goal.yaw
        if self.clearance((goal.x, goal.y, goal_yaw)) < hard:
            raise NoRoute(f"goal {goal.name} ({goal.x:.3f}, {goal.y:.3f}) puts the chassis on an obstacle")
        target = (goal.x, goal.y)
        options = []

        def route(a, b, yaw):
            points = self._grid_route(a, b, yaw, margin, hard, resolution)
            return [(a[0], a[1])] + points

        def can_turn(at, a, b):
            return abs(wrap(b - a)) < 1e-3 or self.turn_clearance(
                at[0], at[1], a, b, obstacles_only=True
            ) >= turn_margin

        # One heading for the whole drive: turn in place at the start if needed,
        # drive, turn in place at the goal if needed. With paper on the floor all
        # four axis headings are tried too: lanes between the sheets only open
        # up for some of them.
        headings = [start[2]] + ([] if free_goal_yaw else [goal_yaw])
        if self.avoid_sheets and len(self.sheets):
            headings += [0.0, math.pi / 2, math.pi, -math.pi / 2]
        tried = []
        for travel in headings:
            if any(abs(wrap(travel - t)) < 1e-3 for t in tried):
                continue
            tried.append(travel)
            final = travel if free_goal_yaw else goal_yaw
            if not can_turn(start, start[2], travel) or not can_turn(target, travel, final):
                continue
            try:
                options.append(Plan([(travel, route(start, target, travel)[1:])], final))
            except NoRoute:
                pass
        # Also: drive on an axis heading, then yaw at an open spot near the goal.
        # Driving backwards or sideways for metres leaves both cameras facing
        # away from the floor tags (blind on odometry); facing the way of travel
        # keeps tags in view. score() charges the blind metres.
        # Only when every route above drives blind, so routes that keep tags in view stay as they were.
        blind_everywhere = bool(options) and min(self.blind_metres(start, o) for o in options) > 0.2
        if abs(wrap(goal_yaw - start[2])) > 1e-3 and not free_goal_yaw and self.blind_cost > 0 and blind_everywhere:
            for travel in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                if not can_turn(start, start[2], travel) or abs(wrap(travel - goal_yaw)) < 1e-3:
                    continue
                for count, pivot in enumerate(self._pivots(target, target, travel, goal_yaw, hard, turn_margin)):
                    if count >= 2:
                        break
                    try:
                        first = route(start, pivot, travel)[1:]
                        second = route(pivot, target, goal_yaw)[1:]
                    except NoRoute:
                        continue
                    options.append(Plan([(travel, first), (goal_yaw, second)], goal_yaw, ["yaw near the goal"]))
        # Neither end has room to yaw (a corner tile, a park): yaw at the
        # nearest open spot on the way (fewest extra metres), then finish at the goal heading.
        if abs(wrap(goal_yaw - start[2])) > 1e-3 and not options:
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
        for option in options:
            self._merge_shifts(start, option)
            option.exposure = self.exposure(start, option)
        return min(options, key=lambda p: self.score(start, p))

    def score(self, start, plan, turn_cost=0.6, paper_cost=10.0):
        """Metres-equivalent: drive + 0.6 per radian turned + 10 per metre of wheel on paper
        (``near_paper`` of that beside it) + ``corner_cost`` per corner + ``blind_cost`` per metre driven with no floor tag in view of either camera.

        turn_cost was 0.15, which made a 90 deg reorientation cost only ~0.24 m,
        so a sideways (heading 90) route that saved a little paper/blind driving
        would win and then yaw in place at the goal. At 0.6 a needless 90 deg
        pivot costs ~0.94 m, so a route that already holds the goal heading is
        preferred unless another heading genuinely saves distance/paper/blind."""
        length = _length([(start[0], start[1])] + plan.waypoints)
        turned = 0.0
        heading = start[2]
        for yaw, _points in plan.segments:
            turned += abs(wrap(yaw - heading))
            heading = yaw
        turned += abs(wrap(plan.goal_yaw - heading))
        paper = 0.0
        if self.avoid_sheets and plan.exposure:
            paper = plan.exposure["metres"] + plan.exposure["turn_metres"] + self.near_paper * plan.exposure["near_metres"]
        blind = self.blind_metres(start, plan) if self.blind_cost > 0 else 0.0
        corners = 0
        here = (start[0], start[1])
        for _yaw, points in plan.segments:
            path = _corners([here] + list(points))
            corners += sum(1 for a, b, c in zip(path, path[1:], path[2:]) if _bend(a, b, c) > SHIFT_BEND)
            here = points[-1] if points else here
        return length + turn_cost * turned + paper_cost * paper + self.corner_cost * corners + self.blind_cost * blind

    def tags_in_view(self, pose, max_distance=2.6, min_pixels=20.0, min_elevation_deg=15.0):
        """Floor tags the head D435 (torso at zero) or the chassis front camera can read at ``pose``.

        A geometric check with the map's camera poses and fields of view: tag
        centre inside the image, at most ``max_distance`` away (the localizer's
        max_tag_distance), seen at least ``min_elevation_deg`` above the floor
        and at least ``min_pixels`` across.
        """
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        seen = 0
        for camera in self._view_cameras():
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ camera["R"]
            position = np.array([x, y, 0.0]) + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ camera["p"]
            for centre, size in self._floor_tag_centres():
                d = rotation.T @ (centre - position)
                if d[2] <= 0.1:
                    continue
                distance = float(np.linalg.norm(d))
                if distance > max_distance:
                    continue
                if abs(math.atan2(d[0], d[2])) > camera["half_h"] or abs(math.atan2(d[1], d[2])) > camera["half_v"]:
                    continue
                elevation = math.asin(min(1.0, position[2] / distance))
                if math.degrees(elevation) < min_elevation_deg:
                    continue
                if size * camera["fx"] / distance * math.sqrt(math.sin(elevation)) < min_pixels:
                    continue
                seen += 1
        return seen

    def blind_metres(self, start, plan, step=0.1):
        """Metres of ``plan`` driven with no floor tag in view (see ``tags_in_view``)."""
        blind = 0.0
        here = (start[0], start[1])
        for yaw, points in plan.segments:
            for point in points:
                count = max(1, int(math.dist(here, point) / step))
                for i in range(count):
                    px = here[0] + (point[0] - here[0]) * i / count
                    py = here[1] + (point[1] - here[1]) * i / count
                    if self.tags_in_view((px, py, yaw)) == 0:
                        blind += math.dist(here, point) / count
                here = point
        return blind

    def _view_cameras(self):
        if getattr(self, "_cameras_cache", None) is None:
            cameras = []
            for name in ("d435", "front_cam"):
                camera = self.cameras.get(name)
                if not camera:
                    continue
                w, qx, qy, qz = camera["quat_wxyz"]
                rotation = np.array([
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w)],
                    [2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w)],
                    [2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy)],
                ]) @ np.diag([1.0, -1.0, -1.0])  # USD camera -> optical (x right, y down, z ahead)
                half_h = math.radians(float(camera["hfov_deg"])) / 2.0
                vfov = camera.get("vfov_deg")
                half_v = math.radians(float(vfov)) / 2.0 if vfov else half_h * float(camera["height"]) / float(camera["width"])
                fx = float(camera["width"]) / 2.0 / math.tan(half_h)
                cameras.append({"R": rotation, "p": np.asarray(camera["xyz"], float), "half_h": half_h,
                                "half_v": half_v, "fx": fx})
            self._cameras_cache = cameras
        return self._cameras_cache

    def _floor_tag_centres(self):
        if getattr(self, "_floor_tags_cache", None) is None:
            self._floor_tags_cache = [
                (np.asarray(tag["center"], float), float(tag["size"]))
                for tag in self.tags.values() if tag.get("kind") != "pallet"
            ]
        return self._floor_tags_cache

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

    def _lanes(self, yaw, axis):
        """Chassis centre lines (world x for axis 0, y for 1) with every wheel clear of the sheets:
        midway between two neighbouring columns / rows, or astride one."""
        if not self.avoid_sheets or not len(self.sheets) or abs(math.sin(2.0 * yaw)) > 0.1:
            return []
        c, s = math.cos(yaw), math.sin(yaw)
        offsets = np.abs((self.wheel_offsets @ np.array([[c, -s], [s, c]]).T)[:, axis])
        outer, inner = float(offsets.max()) + self.wheel_contact, float(offsets.min()) - self.wheel_contact
        bands = sorted({(round(float(r[axis]), 3), round(float(r[axis + 2]), 3)) for r in self.sheets})
        lanes = [(a[1] + b[0]) / 2.0 for a, b in zip(bands, bands[1:]) if b[0] - a[1] >= 2.0 * outer]
        lanes += [(lo + hi) / 2.0 for lo, hi in bands if hi - lo <= 2.0 * inner]
        return [round(v, 4) for v in lanes]

    def _merge_shifts(self, start, plan):
        """Fold a sideways shift of a few cm (from a lane to a stop's line) into the long leg beside it.

        As two corners it stops and re-steers the chassis twice for 2 cm; the drive law takes
        it up as cross-track error while it rolls. A point stays in the route where the
        shift has to wait until the wheels are past a sheet.
        """
        here = (start[0], start[1])
        for index, (yaw, points) in enumerate(plan.segments):
            path = [here] + list(points)
            here = path[-1]
            i = 0
            while i + 1 < len(path):
                a, b = path[i], path[i + 1]
                if math.dist(a, b) > SHIFT_MAX or len(path) < 3:
                    i += 1
                    continue
                before = path[i - 1] if i > 0 else a
                after = path[i + 2] if i + 2 < len(path) else b
                axis = 1 if abs(b[0] - a[0]) > abs(b[1] - a[1]) else 0  # the long legs run along this
                straight = all(abs(q[1 - axis] - p[1 - axis]) < 1e-6 for p, q in ((before, a), (b, after)))
                total = after[axis] - before[axis]
                if not straight or (a[axis] - before[axis]) * total < 0 or (after[axis] - b[axis]) * total < 0:
                    i += 1
                    continue
                # Where to start the shift: at once (no extra point) or 5, 10 ... cm along.
                # The drive law starts a corner lead early and closes the error over SHIFT_RUN.
                best = None
                side = 1 - axis
                sign, length = math.copysign(1.0, total), abs(total)
                for k in range(int(length / 0.05)):
                    at = 0.05 * k
                    begin = max(0.0, at - 0.08)
                    trial = [before] if begin > 0.0 else []
                    for run in [0.03 * n for n in range(20)] + [length]:
                        if begin + run > length:
                            break
                        left = math.exp(-run / SHIFT_RUN)
                        q = [0.0, 0.0]
                        q[axis] = before[axis] + sign * (begin + run)
                        q[side] = after[side] + (before[side] - after[side]) * left
                        trial.append(tuple(q))
                    trial.append(after)
                    report = self.exposure((*before, yaw), Plan([(yaw, trial)], yaw))
                    cost = report["metres"] + self.near_paper * report["near_metres"]
                    if best is None or cost < best[0] - 1e-3:
                        middle = [0.0, 0.0]
                        middle[axis], middle[side] = before[axis] + sign * at, before[side]
                        best = (cost, [tuple(middle)] if k else [])
                if best is None:
                    i += 1
                    continue
                path = path[: max(i - 1, 0)] + [before] + best[1] + [after] + path[i + 3:]
                i += 1
            plan.segments[index] = (yaw, path[1:])

    def _grid_route(self, start, target, yaw, margin, hard, resolution):
        # Grid lines every ``resolution`` plus one through the start and one
        # through the target, so both are exact nodes and no leg is a stub.
        xs = _axis_lines(self.floor[0], self.floor[2], resolution, (start[0], target[0]), self._lanes(yaw, 0))
        ys = _axis_lines(self.floor[1], self.floor[3], resolution, (start[1], target[1]), self._lanes(yaw, 1))
        si, sj = xs.index(start[0]), ys.index(start[1])
        ti, tj = xs.index(target[0]), ys.index(target[1])
        cost_cache = {}
        paper = self.avoid_sheets and len(self.sheets) > 0
        c, s = math.cos(yaw), math.sin(yaw)
        offsets = self.wheel_offsets @ np.array([[c, -s], [s, c]]).T
        reach = self.wheel_contact + self.sheet_margin
        paper_weight = 6.0  # a wheel on paper makes a step this much dearer

        def node_cost(i, j):
            key = (i, j)
            if key not in cost_cache:
                if key == (si, sj):
                    cost_cache[key] = 1.0
                else:
                    pose = (xs[i], ys[j], yaw)
                    obs = self.obstacle_clearance(pose)
                    if obs < hard:
                        cost_cache[key] = None
                    else:
                        floor_gap = self.floor_clearance(pose)
                        gap = min(obs, floor_gap)
                        cost = 10.0 if gap < margin else 1.0
                        if floor_gap < hard:
                            # Past the tiles: keep the cell, but pay to re-enter.
                            cost += 8.0 + 20.0 * (hard - floor_gap)
                        if paper:
                            wheels = offsets + np.array((xs[i], ys[j]))
                            gap_to_paper = self._sheet_distance(wheels).min(axis=1)
                            near = np.clip((reach - gap_to_paper) / max(self.sheet_margin, 1e-6), 0.0, 1.0)
                            on = float(np.where(gap_to_paper < self.wheel_contact, 1.0, self.near_paper * near).sum())
                            cost *= 1.0 + paper_weight * on
                        cost_cache[key] = cost
            return cost_cache[key]

        if node_cost(ti, tj) is None:
            raise NoRoute("the goal is blocked at this heading")
        moves = ((1, 0), (-1, 0), (0, 1), (0, -1))
        turn_cost = self.corner_cost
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


SHIFT_MAX = 0.04  # m; a sideways step this short is taken up while driving, not as a corner
SHIFT_RUN = 0.15  # m; travel over which the drive law closes 63 % of it (cruise speed / cross_track_gain)
SHIFT_BEND = math.radians(30.0)  # less than this is no corner to re-steer for


def _bend(a, b, c):
    """Change of direction at ``b`` (rad)."""
    return abs(wrap(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0])))


def _axis_lines(lo, hi, step, keep, lanes=()):
    """Sorted grid coordinates in ``[lo, hi]``: every ``step``, plus each value in ``keep`` and ``lanes``.

    Regular lines within 1 cm of a kept value are dropped, so no step is tiny; so are
    lanes that close to a value in ``keep``.
    """
    keep = tuple(keep) + tuple(v for v in lanes if lo < v < hi and all(abs(v - k) >= 0.01 for k in keep))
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
