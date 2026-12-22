#!/usr/bin/env python3
"""Seven cartons per layer on the 1000 x 1000 mm pallet, as in the photos, from the original stops.

One layer is a strip of three cartons along one pallet edge (400 mm deep into
the pallet, 300 mm along the edge) and a 2 x 2 block on the rest (400 mm along
that edge, 300 mm deep), with the block's middle left open. Every layer repeats
the first one straight up (column stacking); --interlock turns even layers 90 deg instead. Neighbouring cartons
keep GAP; the layer is centred on the pallet (with the gaps it is 1.04 m deep,
2 cm past the pallet on two sides).

Every carton touches a pallet edge, so the arm never reaches over another
carton, but the inner ones sit 0.2 m inside the edge: 0.73-0.80 m ahead of the
original stops. That is past the upright arm (about 0.71 m), so the torso may
pitch further than the taught -22.9 deg. Per carton, over all original stops,
the gentlest torso that solves is kept:

  1. upright hover (waist pitch 0) and the place pitch as small as possible
     (-22.9, -30, -35, -40, -45 deg);
  2. if no upright hover works, the hover pitched halfway, then fully;

waist yaw stays 0. The cup goes straight down 15 cm from the hover to the place
while the torso runs linearly from the hover torso to the place torso. Both
the hover and the place must also solve REACH_SPARE further out, every pose must
re-solve with retarget_stack's remap at the STOP_ERRORS chassis offsets, and every
joint keeps MIN_MARGIN_DEG from its limit.

    python3 tools/plan_seven.py                                 # table + config/seven_place_poses.yaml
    python3 tools/plan_seven.py --states retarget_out/seven      # also one pose_check file per carton
    python3 tools/plan_seven.py --layout v2 --states retarget_out/seven_v2   # the packed photo layout

--layout v2 is the second photo: the strip of three runs along the west (-x)
edge, 400 mm into the pallet, and the 2 x 2 block is packed with GAP between
its cartons too (no hole in its middle), centred on the pallet in y. Cartons go
down strip far -> near, then the block's far pair (inner, outer), then its near
pair. Only the 1.04 m across x is wider than the pallet: 2 cm past the west and
east edges; in y everything stays on the pallet (strip 0.94 m, block 0.82 m).
Its files are config/seven_v2_place_poses.yaml and seven_v2_layer<N>_place_poses.yaml.

--layout v3 is v2's first five cartons per layer (the west strip far -> near, then
the block's far pair inner, outer), placed only from the west and far stops
(park_west_*, park_far_*): no carton needs the chassis on the near or east side.
Its files are config/seven_v3_place_poses.yaml and seven_v3_layer<N>_place_poses.yaml.
    python3 tools/plan_seven.py --layout v3 --states retarget_out/seven_v3
    python3 tools/plan_seven.py --layout v3 --layers 9 --states retarget_out/seven_v3   # 9 layers

More than SET_LAYERS layers: the lift is a vertical prismatic joint under the waist,
so layer 4 is layer 1 with the whole torso SET_RISE (0.3 m) higher and every other
joint the same; layers 4-6 and 7-9 try layers 1-3's lifts shifted up by 0.3 / 0.6 m
(the same search, so the same solution wherever the shifted lift stays within
LIFT_MAX) and solve again with the lifts that remain where it does not. Two poses
then keep the carried carton and the arm off the taller stack (both relative to the
chassis, passed through by retarget_stack as taught):

  放置升高 (place_raise): the transport arm, the lift raised to the carry lift,
     before 放置提起, when that lift is above the transport pose's;
  放置提起 at that raised lift; then the place poses as solved;
  复位升高 (reset_raise): the reset arm at the hover lift, after 放置回收, so the
     lift only comes down (复位姿态) with the arm folded.

The chassis also drives past that stack with the poses it holds on the way, so from
layer 4 up each layer has its own 运输姿态 and 复位姿态 (TRAVEL, "travel" in the YAML;
retarget_stack puts them in place of the taught ones). They are checked for v3's
stops and routes only, with tools/pallet_sim.

The carry lift of a raised set is the lowest from CARRY_LIFT + 0.3 m per set up that
keeps the carried carton ARRIVE_CLEARANCE above every carton already down along
transport -> (raise) -> carry -> hover (joints interpolated linearly; the carton
modelled as a 0.4 x 0.4 x 0.1 m box under the cup). The arm links themselves are not
checked: run the state files through pose_check before the robot.

The transport pose holds the carton on the chassis' left, so on the way in it
swings over the column on that side. When a layer fails the check in placing
order, each group (strip, block) is tried reversed and the first order where every
carton passes is kept. A layer that still fails is not written, nor any above it.
With v3 that gives 8 layers. The YAML's layer 8 has the strip near -> far, from before
layer 8 had its own carry pose; planned again it goes far -> near like the others (both
are clear in tools/pallet_sim). On layer 9 the
lift is at LIFT_MAX and three cartons have a full-height column on their left (the
arm cannot hold the carton higher beside the chassis: the IK runs out of joint
margin a few cm up or sideways).
    tools/pose_check.sh retarget_out/seven/L1_03_*.yaml --view
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import plan_layer1_places as base  # noqa: E402
import plan_ring8 as ring8  # noqa: E402

from wheel_robot_nav.arm_limits import arm_errors  # noqa: E402
from wheel_robot_stack.chain import chassis_transform  # noqa: E402
from wheel_robot_stack.retarget_stack import ARM, POSES, SIM_NAMES, SUCTION, joints_of  # noqa: E402

CARTON = (0.40, 0.30, 0.10)
GAP = 0.02
HOVER_DZ = 0.15
REACH_SPARE = 0.025
MIN_MARGIN_DEG = 10.0
# chassis stop errors (ahead m, left m, yaw deg) every pose must still re-solve at, with
# retarget_stack's own remap (it keeps the taught joints, i.e. misplaces, when that fails)
STOP_ERRORS = tuple((a, l, y) for a in (0.02, -0.02) for l in (0.01, -0.01) for y in (0.8, -0.8))
PLACE_PITCHES = (-22.9, -30.0, -35.0, -40.0, -45.0)
LIFTS = (0.02, 0.08, 0.15)
SUB_STEPS = 30
TURN_MARGIN = 0.02
DESCENT_NAMES = ["放置下降1", "放置下降2"]
# layers above the third: the same three layers again, the torso this much higher per set
SET_LAYERS = 3
SET_RISE = SET_LAYERS * CARTON[2]
LIFT_MAX = 0.68  # 2 cm under linear_Link's URDF limit (0.70)
ARRIVE_CLEARANCE = 0.03  # carried carton above the cartons already down, on the way in (m)
RAISE_NAME, RESET_RAISE_NAME = "放置升高", "复位升高"
TRANSPORT_NAME, RESET_NAME = "运输姿态", "复位姿态"
# layer: (lift carrying a carton to the stop, lift driving back empty), m; the taught poses' other joints
TRAVEL = {4: (0.50, 0.02), 5: (0.50, 0.10), 6: (0.55, 0.20), 7: (0.65, 0.30), 8: (LIFT_MAX, 0.40)}
# layer 8 needs more than the lift has: waist upright and the carton 8 cm higher on the arm, cup level (deg)
TRAVEL_HIGH_ARM = {8: (0.0, 0.0, -36.2, -45.0, 124.1, -127.1, 24.9, 13.6, 0.5)}


LAYOUTS = {"v1": "seven", "v2": "seven_v2", "v3": "seven_v3"}  # layout -> file prefix
V2_ROTATION = 270  # the photo: strip along the west edge (v2 and v3)
V3_CARTONS = 5  # v3: v2's strip and the block's far pair
# stops a layout may park at (name prefixes); a layout not listed may use every park_ stop
LAYOUT_STOPS = {"v3": ("park_west_", "park_far_")}


def pattern(rotation_deg, layout="v1"):
    """[(name, (x, y), rotated)] for one layer, in placing order; rotation 0 = strip along the -y edge.

    rotated = the 400 mm side along world y. v1 places the strip, then the
    block's inner row, then its outer row, the block pushed out to the side edges.
    v2 packs the block (GAP between all cartons) and, turned V2_ROTATION, places
    the strip far -> near, then the block's far pair, then its near pair.
    """
    depth = CARTON[0] + GAP + CARTON[1] + GAP + CARTON[1]
    y0 = -depth / 2.0
    strip_y = y0 + CARTON[0] / 2.0
    inner_y = y0 + CARTON[0] + GAP + CARTON[1] / 2.0
    outer_y = inner_y + CARTON[1] + GAP
    pitch = CARTON[1] + GAP
    if layout in ("v2", "v3"):
        block_x = (CARTON[0] + GAP) / 2.0  # packed, centred
        cells = [("strip_far", (-pitch, strip_y), True), ("strip_mid", (0.0, strip_y), True),
                 ("strip_near", (pitch, strip_y), True),
                 ("block_far_in", (-block_x, inner_y), False), ("block_far_out", (-block_x, outer_y), False),
                 ("block_near_in", (block_x, inner_y), False), ("block_near_out", (block_x, outer_y), False)]
        if layout == "v3":
            cells = cells[:V3_CARTONS]
    else:
        block_x = 0.5 - CARTON[0] / 2.0  # block cartons flush with the pallet's side edges
        cells = [("strip_L", (-pitch, strip_y), True), ("strip_M", (0.0, strip_y), True), ("strip_R", (pitch, strip_y), True),
                 ("inner_L", (-block_x, inner_y), False), ("inner_R", (block_x, inner_y), False),
                 ("outer_L", (-block_x, outer_y), False), ("outer_R", (block_x, outer_y), False)]
    a = math.radians(rotation_deg)
    c, s = round(math.cos(a)), round(math.sin(a))
    turned = rotation_deg % 180 != 0
    return [(n, (round(c * x - s * y, 4), round(s * x + c * y, 4)), r != turned) for n, (x, y), r in cells]


def group_orders(cells):
    """``cells`` as given, then with each group (name prefix before "_": strip, block) reversed, then both."""
    groups = []
    for cell in cells:
        if groups and groups[-1][0] == cell[0].split("_")[0]:
            groups[-1][1].append(cell)
        else:
            groups.append((cell[0].split("_")[0], [cell]))
    out = []
    for mask in range(1 << len(groups)):
        out.append([c for k, (_name, members) in enumerate(groups) for c in (members[::-1] if mask >> k & 1 else members)])
    return out


def size_of(rotated):
    return (CARTON[1], CARTON[0]) if rotated else (CARTON[0], CARTON[1])


class Planner:
    def __init__(self, map_path, stop_prefixes=("park_",)):
        self.p = base.Planner(map_path)
        self.ring = ring8.Ring(self.p)
        self.chain = self.ring.chain
        self.stops = {n: s for n, s in self.p.stops.items() if n.startswith(tuple(stop_prefixes))}

    def torso(self, q, lift, pitch):
        return ring8.with_torso(q, lift, math.radians(pitch))

    def ok(self, T, chassis, lift, pitch, seeds):
        r = self.ring.solve(T, chassis, lift, math.radians(pitch), seeds)
        return r if r and r[0] >= MIN_MARGIN_DEG else None

    def descend(self, q_hover, hover_T, chassis, lift, pitch_h, pitch_p):
        q, kept = dict(q_hover), []
        for i in range(1, SUB_STEPS + 1):
            f = i / SUB_STEPS
            T = hover_T.copy()
            T[2, 3] -= f * HOVER_DZ
            nxt = self.chain.solve(chassis @ T, self.torso(q, lift, pitch_h + f * (pitch_p - pitch_h)), chassis, ARM,
                                   prefer=q, limits=self.ring.limits, iterations=200, pull=0.0)
            if nxt is None or arm_errors({n: nxt[n] for n in ARM}):
                return None
            q = nxt
            if i in (SUB_STEPS // 3, 2 * SUB_STEPS // 3, SUB_STEPS):
                kept.append(dict(q))
        return kept

    def candidates(self, centre):
        out = []
        for name, s in self.stops.items():
            chassis = chassis_transform(s["x"], s["y"], s["yaw"])
            local = np.linalg.inv(chassis) @ np.array([centre[0], centre[1], 0.0, 1.0])
            if 0.45 <= local[0] <= 0.88 and -0.25 <= local[1] <= 0.32:
                out.append((name, s, chassis, float(local[0]), float(local[1])))
        return out

    def plan_box(self, name, centre, rotated, layer, used=()):
        """Gentlest torso over the stops not used yet in this layer; all stops only if none of those solves."""
        r = self._plan_box(name, centre, rotated, layer, set(used))
        return r if r["ok"] or not used else self._plan_box(name, centre, rotated, layer, set())

    @staticmethod
    def lifts_for(layer):
        """Lift candidates of a layer: LIFTS shifted up SET_RISE per set, within LIFT_MAX."""
        rise = (layer - 1) // SET_LAYERS * SET_RISE
        lifts = [round(lift + rise, 3) for lift in LIFTS if lift + rise <= LIFT_MAX + 1e-9]
        if rise and len(lifts) < len(LIFTS) and LIFT_MAX not in lifts:
            lifts.append(LIFT_MAX)
        return lifts

    def _plan_box(self, name, centre, rotated, layer, skip):
        z_place = self.ring.place_z + (layer - 1) * CARTON[2]
        carton_yaw = 90.0 if rotated else 0.0
        base_heading = base.wrap_deg(carton_yaw + self.p.cup_minus_carton)
        best = None
        for pitch_p in PLACE_PITCHES:
            for hover_frac in (0.0, 0.5, 1.0):
                pitch_h = hover_frac * pitch_p
                for park, s, chassis, ahead, left in self.candidates(centre):
                    if park in skip:
                        continue
                    for world_heading in (base_heading, base.wrap_deg(base_heading + 180.0)):
                        heading = base.wrap_deg(world_heading - math.degrees(s["yaw"]))
                        for lift in self.lifts_for(layer):
                            r = self.try_one(chassis, ahead, left, heading, z_place, lift, pitch_h, pitch_p,
                                             (s["x"], s["y"], s["yaw"]))
                            if r and (best is None or r["margin_deg"] > best["margin_deg"]):
                                best = dict(r, park=park, park_pose=(s["x"], s["y"], s["yaw"]), ahead=ahead,
                                            left=left, heading=heading, lift=lift, pitch_h=pitch_h, pitch_p=pitch_p)
                if best:  # gentlest torso first: stop at the first level that solves
                    return dict(best, name=name, centre=centre, rotated=rotated, layer=layer, ok=True)
        return {"name": name, "centre": centre, "rotated": rotated, "layer": layer, "ok": False}

    def survives_stop_error(self, qs, stop):
        x, y, yaw = stop
        c, s = math.cos(yaw), math.sin(yaw)
        for da, dl, dyaw in STOP_ERRORS:
            measured = (x + c * da - s * dl, y + s * da + c * dl, yaw + math.radians(dyaw))
            for q in qs:
                _values, problem = self.p.remapper.remap(q, stop, measured)
                if problem:
                    return False
        return True

    def try_one(self, chassis, ahead, left, heading, z_place, lift, pitch_h, pitch_p, stop):
        hover_T = self.ring.cup(ahead, left, z_place + HOVER_DZ, heading)
        hov = self.ok(hover_T, chassis, lift, pitch_h, self.ring.seeds)
        if hov is None:
            return None
        if self.ok(self.ring.cup(ahead + REACH_SPARE, left, z_place + HOVER_DZ, heading), chassis, lift, pitch_h,
                   [hov[1]]) is None:
            return None
        down = self.descend(hov[1], hover_T, chassis, lift, pitch_h, pitch_p)
        if down is None:
            return None
        q1, q2, q_place = down
        if self.ok(self.ring.cup(ahead + REACH_SPARE, left, z_place, heading), chassis, lift, pitch_p, [q_place]) is None:
            return None
        margin = min(base.margin_deg(q) for q in (hov[1], q1, q2, q_place))
        if margin < MIN_MARGIN_DEG or not self.survives_stop_error([hov[1], q1, q2, q_place], stop):
            return None
        return {"hover": hov[1], "down": [q1, q2], "place": q_place, "margin_deg": margin,
                "drift_mm": self.ring.drift_mm([hov[1], q1, q2, q_place], chassis, (ahead, left))}


def _box_points():
    """The carried carton in the cup frame: a grid over a 0.4 x 0.4 x 0.1 m box under the cup (cup z points into it)."""
    g = np.linspace(-0.2, 0.2, 5)
    return np.array([(x, y, z, 1.0) for x in g for y in g for z in (0.0, 0.05, CARTON[2])]).T


CARRIED = _box_points()


def placed_boxes(rows, riser_top):
    """World boxes (lo, hi) of the cartons in ``rows``."""
    out = []
    for r in rows:
        sx, sy = size_of(r["rotated"])
        (cx, cy), bottom = r["centre"], riser_top + (r["layer"] - 1) * CARTON[2]
        out.append((np.array([cx - sx / 2, cy - sy / 2, bottom]), np.array([cx + sx / 2, cy + sy / 2, bottom + CARTON[2]])))
    return out


def clearance_along(planner, path, chassis, boxes, steps=20):
    """Least distance (m) from the carried carton to ``boxes`` along joint dicts ``path`` (linear in joints)."""
    if not boxes:
        return math.inf
    lo = np.array([b[0] for b in boxes])
    hi = np.array([b[1] for b in boxes])
    worst = math.inf
    for a, b in zip(path, path[1:]):
        for f in np.linspace(0.0, 1.0, steps + 1):
            q = {k: a[k] + f * (b[k] - a[k]) for k in a}
            pts = (planner.chain.fk(q, chassis) @ CARRIED)[:3].T  # (n, 3)
            gap = np.maximum(np.maximum(lo[None] - pts[:, None], pts[:, None] - hi[None]), 0.0)
            worst = min(worst, float(np.sqrt((gap ** 2).sum(axis=2)).min()))
    return worst


def travel_poses(layer):
    """{pose name: [lift m, waist pitch, waist yaw, J1..J7 deg]} to drive with at this layer; {} = as taught."""
    if layer not in TRAVEL:
        return {}
    by_name = {p[0]: p for p in POSES}
    out = {}
    for name, lift in zip((TRANSPORT_NAME, RESET_NAME), TRAVEL[layer]):
        p = by_name[name]
        out[name] = [lift, p[2], p[3], *p[4]]
    if layer in TRAVEL_HIGH_ARM:
        out[TRANSPORT_NAME][1:] = TRAVEL_HIGH_ARM[layer]
    return out


def travel_pose(layer, name):
    """The pose tuple held at this layer: its own, or the taught one."""
    v = travel_poses(layer).get(name)
    return (name, v[0], v[1], v[2], tuple(v[3:])) if v else {p[0]: p for p in POSES}[name]


def plan_arrival(planner, r, before):
    """Carry lift, the extra poses and the carton's clearance for coming in over the cartons ``before``."""
    transport = joints_of(travel_pose(r["layer"], TRANSPORT_NAME))
    carry_arm = planner.p.example[base.CARRY]
    chassis = chassis_transform(*r["park_pose"])
    boxes = placed_boxes(before, planner.ring.place_z - CARTON[2])
    rise = (r["layer"] - 1) // SET_LAYERS * SET_RISE
    first = round(min(ring8.CARRY_LIFT + rise, LIFT_MAX), 3)
    candidates = [first] if not rise else sorted({first, LIFT_MAX, *(round(float(v), 3) for v in np.arange(first, LIFT_MAX + 1e-9, 0.05))})
    best = None
    for lift in candidates:
        carry = ring8.with_torso(carry_arm, lift, 0.0)
        raise_q = dict(transport, linear_Link=lift) if lift > transport["linear_Link"] + 1e-6 else None
        path = [transport] + ([raise_q] if raise_q else []) + [carry, r["hover"]]
        gap = clearance_along(planner, path, chassis, boxes)
        best = {"carry_lift": lift, "carry": carry, "raise": raise_q, "clearance": gap}
        if not rise or gap >= ARRIVE_CLEARANCE:
            break
    reset = joints_of(travel_pose(r["layer"], RESET_NAME))
    best["reset_raise"] = dict(reset, linear_Link=r["hover"]["linear_Link"]) if rise else None
    best["ok"] = not rise or best["clearance"] >= ARRIVE_CLEARANCE
    return best


def turn_clearance(rows, below):
    """Least clearance of the chassis turning in place at each stop to the cartons down by then (m)."""
    out = []
    for i, r in enumerate(rows):
        if not r["ok"]:
            out.append((math.nan, ""))
            continue
        px, py = r["park_pose"][:2]
        worst = (math.inf, "")
        for other in below + rows[: i + 1]:
            d = ring8.rect_distance(px, py, other["centre"], size_of(other["rotated"])) - ring8.CHASSIS_CORNER
            worst = min(worst, (d, f"L{other['layer']} {other['name']}"))
        out.append(worst)
    return out


def deg_row(q):
    return ring8.deg_row(q)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", default=str(base.ROOT / "wheel_robot_floor_tags_1x1.json"))
    parser.add_argument("--layers", type=int, default=3, help="layers to plan")
    parser.add_argument("--interlock", action="store_true", help="turn even layers 90 deg (default: same pattern on every layer)")
    parser.add_argument("--rotation", type=int, default=-1, help="layer-1 pattern rotation (0/90/180/270; default: best)")
    parser.add_argument("--layout", choices=sorted(LAYOUTS), default="v1",
                        help="v1: first photos (block split to the side edges); v2: packed, strip along the west edge; "
                             "v3: v2's first five cartons, from the west and far stops only")
    parser.add_argument("--yaml", default="", help="default config/<seven|seven_v2>_place_poses.yaml")
    parser.add_argument("--states", default="", help="also write one pose_check state file per carton here")
    args = parser.parse_args()
    prefix = LAYOUTS[args.layout]
    if not args.yaml:
        args.yaml = str(base.ROOT / f"src/wheel_robot_stack/config/{prefix}_place_poses.yaml")
    if args.layout in ("v2", "v3") and args.rotation < 0:
        args.rotation = V2_ROTATION
    stop_prefixes = LAYOUT_STOPS.get(args.layout, ("park_",))
    planner = Planner(args.map, stop_prefixes)
    print(f"stops: {', '.join(sorted(planner.stops))}")

    def score(rows):
        # failures, then the deepest pitch used, then the summed pitch
        return (sum(not r["ok"] for r in rows), max(-r.get("pitch_p", -90) for r in rows),
                sum(-r.get("pitch_p", -90) - r.get("pitch_h", -90) for r in rows))

    rotations = [args.rotation] if args.rotation >= 0 else [0, 90, 180, 270]
    best = None
    def plan_layer(cells, layer):
        rows = []
        for n, c, rotated in cells:
            rows.append(planner.plan_box(n, c, rotated, layer, [x["park"] for x in rows if x["ok"]]))
        # a stop used twice: move one of its cartons to a free stop if it has one
        for park in {x["park"] for x in rows if x["ok"]}:
            sharing = [i for i, x in enumerate(rows) if x["ok"] and x["park"] == park]
            for i in sharing[:-1] if len(sharing) > 1 else []:
                taken = {x["park"] for j, x in enumerate(rows) if x["ok"] and j != i}
                n, c, rotated = cells[i]
                alt = planner._plan_box(n, c, rotated, layer, taken)
                if alt["ok"]:
                    rows[i] = alt
        return rows

    def with_arrivals(rows, below):
        for i, r in enumerate(rows):
            r["arrival"] = plan_arrival(planner, r, below + [x for x in rows[:i] if x["ok"]]) if r["ok"] else None
        return all(r["arrival"]["ok"] for r in rows if r["ok"])

    for rot in rotations:
        layers = []
        for layer in range(1, args.layers + 1):
            r = rot if (layer % 2 or not args.interlock) else (rot + 90) % 360
            below = [x for _r, rows in layers for x in rows if x["ok"]]
            base_cells = pattern(r, args.layout)
            rows = plan_layer(base_cells, layer)
            if not with_arrivals(rows, below):
                for cells in group_orders(base_cells)[1:]:
                    alt = plan_layer(cells, layer)
                    if all(x["ok"] for x in alt) and with_arrivals(alt, below):
                        print(f"layer {layer}: placing order {' -> '.join(c[0] for c in cells)} "
                              "(the carton comes in clear of the stack)", flush=True)
                        rows = alt
                        break
            layers.append((r, rows))
        total = score([row for _r, rows in layers for row in rows])
        print(f"layer-1 rotation {rot:3d}: {total[0]} unsolved, deepest place pitch {total[1]:.1f} deg", flush=True)
        if best is None or total < best[0]:
            best = (total, rot, layers)
    _total, rot, layers = best
    print(f"\nusing layer-1 rotation {rot} deg (strip along the "
          f"{ {0: '-y (near)', 90: '+x (east)', 180: '+y (far)', 270: '-x (west)'}[rot]} edge)\n")

    out, below, unsafe = [], [], []
    arrival_ok = True
    for (r_deg, rows) in layers:
        turns = turn_clearance(rows, below)
        arrivals = [r.get("arrival") for r in rows]
        layer_ok = all(a["ok"] for a in arrivals if a)
        arrival_ok = arrival_ok and layer_ok
        if not layer_ok or unsafe:
            unsafe.append(rows[0]["layer"])  # and every layer above it: they stand on this one
        print(f"layer {rows[0]['layer']} (pattern turned {r_deg} deg)")
        print("  box      park           centre (x, y)    size     ahead   left   lift  hover/place pitch  margin  drift  turn"
              "      carry lift  carton clear")
        for r, (d, near), arr in zip(rows, turns, arrivals):
            sx, sy = size_of(r["rotated"])
            head = f"  {r['name']:<8} {r.get('park', ''):<13}  ({r['centre'][0]:+.3f}, {r['centre'][1]:+.3f})  {sx * 1000:.0f}x{sy * 1000:.0f}"
            if not r["ok"]:
                print(head + "   NO SOLUTION")
                continue
            flag = "" if d >= TURN_MARGIN else "  <- turn"
            clear = "-" if math.isinf(arr["clearance"]) else f"{arr['clearance'] * 100:.1f} cm"
            if not arr["ok"]:
                clear += "  <- carton too low coming in"
            print(head + f"  {r['ahead']:.3f} {r['left']:+.3f}  {r['lift']:.2f}  {r['pitch_h']:6.1f} / {r['pitch_p']:6.1f}"
                         f"   {r['margin_deg']:5.1f}°  {r['drift_mm']:3.1f}mm  {d * 100:+.1f} cm{flag}"
                         f"   {arr['carry_lift']:.3f}{' +raise' if arr['raise'] else ''}  {clear}")
        parks = [r.get("park") for r in rows if r["ok"]]
        shared = sorted({p for p in parks if parks.count(p) > 1})
        if shared:
            print(f"  note: more than one carton from {', '.join(shared)}")
        print()
        for i, (r, arr) in enumerate(zip(rows, arrivals)):
            if not r["ok"] or r["layer"] in unsafe:
                continue
            poses = {}
            if arr["raise"]:
                poses[RAISE_NAME] = deg_row(arr["raise"])
            poses.update({base.CARRY: deg_row(arr["carry"]), base.HOVER: deg_row(r["hover"]),
                          DESCENT_NAMES[0]: deg_row(r["down"][0]), DESCENT_NAMES[1]: deg_row(r["down"][1]),
                          base.PLACE: deg_row(r["place"]), base.RETRACT: deg_row(r["hover"])})
            if arr["reset_raise"]:
                poses[RESET_RAISE_NAME] = deg_row(arr["reset_raise"])
            sx, sy = size_of(r["rotated"])
            px, py, pyaw = r["park_pose"]
            out.append({
                "layer": r["layer"], "order": i + 1, "name": r["name"], "park": r["park"],
                "dock": {"x": px, "y": py, "yaw_deg": round(math.degrees(pyaw), 3)},
                "carton": {"centre": list(r["centre"]), "size": [sx, sy, CARTON[2]],
                           "bottom_z_above_riser": round((r["layer"] - 1) * CARTON[2], 3)},
                "torso": {"lift": r["lift"], "hover_pitch_deg": round(r["pitch_h"], 1), "place_pitch_deg": round(r["pitch_p"], 1)},
                "joint_margin_deg": round(r["margin_deg"], 1), "descent_drift_mm": round(r["drift_mm"], 1),
                **({} if math.isinf(arr["clearance"]) else {"arrive_clearance_m": round(arr["clearance"], 3)}),
                "joints_note": "lift m, waist pitch deg, waist yaw deg, J1..J7 deg",
                "poses": poses,
            })
        below = below + rows
    if args.layout == "v3":
        shape = f"{V3_CARTONS} per layer (v3): strip of 3 + the packed block's far pair, from {'/'.join(p + '*' for p in stop_prefixes)} only"
    else:
        shape = f"seven per layer ({args.layout}): strip of 3 + 2x2 block" + (" packed" if args.layout == "v2" else "")
    travel = {layer: travel_poses(layer) for layer in sorted({b["layer"] for b in out}) if layer in TRAVEL}
    Path(args.yaml).write_text(yaml.safe_dump(
        {"pattern": shape + ", " + ("turned 90 deg on even layers" if args.interlock else "same on every layer (column stack)"),
         "layout": args.layout, "layer1_rotation_deg": rot,
         **({"travel": travel} if travel else {}), "boxes": out}, allow_unicode=True, sort_keys=False))
    if unsafe:
        print(f"NOT written: layer(s) {', '.join(map(str, unsafe))}: the carried carton comes in too low over the stack")
    print(f"wrote {args.yaml}")
    # one file per layer in plan_layer1_places' format (park -> poses), for retarget_stack --layer
    for layer in sorted({b["layer"] for b in out}):
        path = Path(args.yaml).with_name(f"{prefix}_layer{layer}_place_poses.yaml")
        slots = [{"slot": b["order"], "name": b["name"], "park": b["park"], "dock": b["dock"], "carton": b["carton"],
                  "torso": b["torso"], "poses": b["poses"]} for b in out if b["layer"] == layer]
        path.write_text(yaml.safe_dump({"layer": layer, **({"travel": travel[layer]} if layer in travel else {}), "slots": slots}, allow_unicode=True, sort_keys=False))
        print(f"wrote {path}")
    if args.states:
        write_states(args.states, out)
    return 0 if arrival_ok and all(r["ok"] for _r, rows in layers for r in rows) else 2


def write_states(folder, boxes):
    """One pose_check state file per carton: the chassis at its stop, the cartons down before it, the target."""
    names = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"] + ARM
    Path(folder).mkdir(parents=True, exist_ok=True)
    for old in Path(folder).glob("L*_*.yaml"):
        old.unlink()
    def carton(b):
        return {"name": f"L{b['layer']} {b['name']}", "centre": b["carton"]["centre"], "size": b["carton"]["size"],
                "bottom": b["carton"]["bottom_z_above_riser"]}

    for i, b in enumerate(boxes):
        d = b["dock"]
        base_txt = f"{d['x']},{d['y']},{d['yaw_deg']}"
        reset = travel_pose(b["layer"], RESET_NAME)
        seq = list(b["poses"].items()) + [("复位姿态", [reset[1], reset[2], reset[3], *reset[4]])]
        states = []
        for n, v in seq:
            q = [float(v[0]), math.radians(v[1]), math.radians(v[2])] + [math.radians(a) for a in v[3:]]
            states.append({"name": SIM_NAMES.get(n, n), "description": n, "joints": [round(a, 6) for a in q],
                           "base": base_txt, "suction": SUCTION.get(n)})
        doc = {"stop": b["park"], "joint_names": names, "cartons": [carton(o) for o in boxes[:i]],
               "target": carton(b), "states": states}
        (Path(folder) / f"L{b['layer']}_{b['order']:02d}_{b['name']}_{b['park']}.yaml").write_text(
            yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))
    print(f"wrote {len(boxes)} state files to {folder}")


if __name__ == "__main__":
    sys.exit(main())
