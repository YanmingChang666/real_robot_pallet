#!/usr/bin/env python3
"""Eight cartons in a ring on the 1000 x 1000 mm pallet (3 x 3, centre left empty), upright torso.

The torso stays upright (waist pitch 0, waist yaw 0) on arrival and at the hover
over the cell. Only the final descent pitches the waist: from the hover the
cup goes straight down while the waist pitch runs from 0 to the place pitch of
the taught example (-22.9 deg). Upright, the arm cannot reach the place height
this far out from the original stops (about 0.53-0.58 m ahead of the chassis
centre, the cells are 0.60-0.66 m out); at the hover height it can.

The cells use the original navigation stops of the tile map (no stop moves).
Compact layout: 2 cm between neighbouring cartons, every carton as close to
the pallet centre as the arm can place it from its stop.

          corners and N/S middles: 300 mm along x, 400 mm along y
          W/E middles:             400 mm along x, 300 mm along y

    ring_1  NW  park_west_1      ring_2  N  park_far_2     ring_3  NE  park_far_3
    ring_7  W   park_west_9              (empty)           ring_8  E   park_east_10
    ring_4  SW  park_near_6      ring_5  S  park_near_7    ring_6  SE  park_east_8

Each cell starts at its compact spot (2 cm from the N/S middle or from the W/E
middle row) and steps outward 5 mm at a time until the plan solves with at
least MIN_MARGIN_DEG of joint margin. The left arm reaches furthest with the
cell to the chassis' left, so NE and SW are placed from the far/near stops
and get their compact spot; NW, SE, W and E are reached from the side stops
and stop short of it. The hover is 15 cm above the place height; a cell whose
upright hover does not keep REACH_SPARE of reach goes higher (up to 30 cm).
Every stop is also checked for the chassis turning in place next to the
cartons already down (swept circle of the bumper corners).

    python3 tools/plan_ring8.py                     # table, writes config/ring8_place_poses.yaml
    python3 tools/plan_ring8.py --states retarget_out/ring8   # also one pose_check state file per stop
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

from wheel_robot_nav.arm_limits import arm_errors  # noqa: E402
from wheel_robot_stack.chain import _axis_angle, chassis_transform  # noqa: E402
from wheel_robot_stack.retarget_stack import ARM, POSES, joints_of  # noqa: E402

CARTON = (0.40, 0.30, 0.10)
CHASSIS_CORNER = math.hypot(0.345, 0.274)  # swept radius of the bumper corners when turning in place
TURN_MARGIN = 0.02
REACH_SPARE = 0.025  # the upright hover must also solve this much further out (stop error)
HOVER_HEIGHTS = (0.15, 0.20, 0.25, 0.30)
GAP = 0.02
MIN_MARGIN_DEG = 10.0
STEP = 0.005
MAX_STEPS = 40
SUB_STEPS = 30  # IK steps of the descent
LIFT = 0.02
CARRY_LIFT = 0.135
DESCENT_NAMES = ["放置下降1", "放置下降2"]  # 1/3 and 2/3 of the way down


def ring_cells():
    """[(name, park, rotated, fixed (axis, value), moving axis, compact value, outward sign)] in placing order.

    rotated = 400 mm side along y. Rows sit 2 cm off the W/E middles (y = 0.15 + GAP + 0.20);
    the N/S middles sit on x = 0, the corners 2 cm off them (x = 0.15 + GAP + 0.15),
    the W/E middles 2 cm off the N/S middles' column (x = 0.15 + GAP + 0.20).
    """
    row = CARTON[1] / 2.0 + GAP + CARTON[0] / 2.0
    corner = CARTON[1] / 2.0 + GAP + CARTON[1] / 2.0
    middle = CARTON[1] / 2.0 + GAP + CARTON[0] / 2.0
    return [
        ("ring_1", "park_west_1", True, ("y", row), "x", -corner, -1),
        ("ring_2", "park_far_2", True, ("x", 0.0), "y", row, +1),
        ("ring_3", "park_far_3", True, ("y", row), "x", corner, +1),
        ("ring_4", "park_near_6", True, ("y", -row), "x", -corner, -1),
        ("ring_5", "park_near_7", True, ("x", 0.0), "y", -row, -1),
        ("ring_6", "park_east_8", True, ("y", -row), "x", corner, +1),
        ("ring_7", "park_west_9", False, ("y", 0.0), "x", -middle, -1),
        ("ring_8", "park_east_10", False, ("y", 0.0), "x", middle, +1),
    ]


def place_cell(ring, name, park, rotated, fixed, moving, compact, sign):
    """The closest cell to the compact spot that solves; also how far out it had to go."""
    for k in range(MAX_STEPS + 1):
        v = round(compact + sign * STEP * k, 4)
        centre = (v, fixed[1]) if moving == "x" else (fixed[1], v)
        r = ring.plan(name, park, centre, rotated)
        if r["ok"]:
            r["outward_mm"] = 1000.0 * STEP * k
            return r
    return {"name": name, "park": park, "centre": centre, "rotated": rotated, "ok": False,
            "ahead": float("nan"), "left": float("nan")}


def rect_distance(px, py, centre, size):
    dx = max(abs(px - centre[0]) - size[0] / 2.0, 0.0)
    dy = max(abs(py - centre[1]) - size[1] / 2.0, 0.0)
    return math.hypot(dx, dy)


def turn_clearance(rows):
    """Per row: least clearance (m) of the chassis turning in place at its stop to the cartons down by then."""
    out = []
    for i, r in enumerate(rows):
        px, py = r["park_pose"][:2] if r["ok"] else (float("nan"),) * 2
        worst = (math.inf, "")
        for other in rows[: i + 1]:
            d = rect_distance(px, py, other["centre"], size_of(other["rotated"])) - CHASSIS_CORNER
            worst = min(worst, (d, other["name"]))
        out.append(worst)
    return out


def gaps(rows):
    """Smallest gap between each pair of cartons that face each other (m)."""
    out = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            sa, sb = size_of(a["rotated"]), size_of(b["rotated"])
            gx = abs(a["centre"][0] - b["centre"][0]) - (sa[0] + sb[0]) / 2.0
            gy = abs(a["centre"][1] - b["centre"][1]) - (sa[1] + sb[1]) / 2.0
            if gx < 0.25 and gy < 0.25 and (gx < 0 or gy < 0):
                out.append((a["name"], b["name"], max(gx, gy)))
    return out


def size_of(rotated):
    return (CARTON[1], CARTON[0]) if rotated else (CARTON[0], CARTON[1])


def with_torso(q, lift, pitch):
    out = dict(q)
    out.update(linear_Link=lift, waist_pitch_Link=pitch, waist_yaw_Link=0.0)
    return out


class Ring:
    def __init__(self, planner):
        self.p = planner
        self.chain = planner.chain
        self.limits = planner.remapper.limits
        self.place_pitch = planner.example[base.PLACE]["waist_pitch_Link"]
        self.place_z = planner.place_local[2, 3]  # cup height in the chassis frame at the place
        self.cup_R0 = planner.hover_local[:3, :3]
        self.cup_h0 = base.cup_heading(planner.hover_local)
        by_name = {p[0]: p for p in POSES}
        self.seeds = [planner.example[base.HOVER], planner.example[base.PLACE], joints_of(by_name["放置提起"])]

    def cup(self, ahead, left, z, heading):
        T = np.eye(4)
        T[:3, :3] = _axis_angle((0, 0, 1), math.radians(heading - self.cup_h0)) @ self.cup_R0
        T[:3, 3] = [ahead, left, z]
        return T

    def solve(self, T_local, chassis, lift, pitch, seeds):
        best = None
        for seed in seeds:
            q = with_torso(seed, lift, pitch)
            r = self.chain.solve(chassis @ T_local, q, chassis, ARM, prefer=q, limits=self.limits, iterations=400, pull=0.0)
            if r is None or arm_errors({n: r[n] for n in ARM}):
                continue
            m = base.margin_deg(r)
            if best is None or m > best[0]:
                best = (m, r)
        return best

    def descend(self, q_hover, hover_T, dz, chassis):
        """Cup straight down by dz while the waist pitch goes 0 -> place pitch; joints at 1/3, 2/3 and the end."""
        q = dict(q_hover)
        kept, worst = [], 0.0
        for i in range(1, SUB_STEPS + 1):
            f = i / SUB_STEPS
            T = hover_T.copy()
            T[2, 3] -= f * dz
            nxt = self.chain.solve(chassis @ T, with_torso(q, LIFT, f * self.place_pitch), chassis, ARM, prefer=q,
                                   limits=self.limits, iterations=200, pull=0.0)
            if nxt is None or arm_errors({n: nxt[n] for n in ARM}):
                return None
            worst = max(worst, max(abs(nxt[n] - q[n]) for n in ARM))
            q = nxt
            if i in (SUB_STEPS // 3, 2 * SUB_STEPS // 3, SUB_STEPS):
                kept.append(dict(q))
        return kept, math.degrees(worst)

    def drift_mm(self, qs, chassis, line_xy):
        """Largest horizontal distance of the cup from the vertical line on joint-linear moves between qs."""
        worst = 0.0
        for a, b in zip(qs, qs[1:]):
            for k in range(1, 20):
                f = k / 20
                q = {n: a[n] + f * (b[n] - a[n]) for n in a}
                T = np.linalg.inv(chassis) @ self.chain.fk(q, chassis)
                worst = max(worst, math.hypot(T[0, 3] - line_xy[0], T[1, 3] - line_xy[1]))
        return worst * 1000.0

    def plan(self, name, park_name, centre, rotated):
        park = self.p.stops[park_name]
        chassis = chassis_transform(park["x"], park["y"], park["yaw"])
        local = np.linalg.inv(chassis) @ np.array([centre[0], centre[1], 0.0, 1.0])
        ahead, left = float(local[0]), float(local[1])
        # carton yaw in the world: 90 deg when its 400 mm side runs along y
        carton_yaw = 90.0 if rotated else 0.0
        base_heading = base.wrap_deg(carton_yaw + self.p.cup_minus_carton)
        out = {"name": name, "park": park_name, "centre": centre, "rotated": rotated, "ahead": ahead, "left": left,
               "park_pose": (park["x"], park["y"], park["yaw"]), "ok": False}
        for dz in HOVER_HEIGHTS:
            best = None
            for world_heading in (base_heading, base.wrap_deg(base_heading + 180.0)):
                heading = base.wrap_deg(world_heading - math.degrees(park["yaw"]))
                hover_T = self.cup(ahead, left, self.place_z + dz, heading)
                hov = self.solve(hover_T, chassis, LIFT, 0.0, self.seeds)
                if hov is None:
                    continue
                spare = self.solve(self.cup(ahead + REACH_SPARE, left, self.place_z + dz, heading), chassis, LIFT, 0.0,
                                   [hov[1]])
                if spare is None:
                    continue
                down = self.descend(hov[1], hover_T, dz, chassis)
                if down is None:
                    continue
                (q1, q2, q_place), step = down
                margin = min(hov[0], base.margin_deg(q1), base.margin_deg(q2), base.margin_deg(q_place))
                if best is None or margin > best["margin_deg"]:
                    best = {"heading": heading, "hover": hov[1], "down": [q1, q2], "place": q_place,
                            "margin_deg": margin, "step_deg": step, "dz": dz,
                            "drift_mm": self.drift_mm([hov[1], q1, q2, q_place], chassis, (ahead, left))}
            if best and best["margin_deg"] >= MIN_MARGIN_DEG:
                carry = with_torso(self.p.example[base.CARRY], CARRY_LIFT, 0.0)
                out.update(best, ok=True, carry=carry)
                return out
        return out


def deg_row(q):
    return [round(q["linear_Link"], 4)] + [round(math.degrees(q[n]), 2) for n in ["waist_pitch_Link", "waist_yaw_Link"] + ARM]


def poses_of(r):
    return {base.CARRY: deg_row(r["carry"]), base.HOVER: deg_row(r["hover"]),
            DESCENT_NAMES[0]: deg_row(r["down"][0]), DESCENT_NAMES[1]: deg_row(r["down"][1]),
            base.PLACE: deg_row(r["place"]), base.RETRACT: deg_row(r["hover"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", default=str(base.ROOT / "wheel_robot_floor_tags_1x1.json"))
    parser.add_argument("--yaml", default=str(base.ROOT / "src/wheel_robot_stack/config/ring8_place_poses.yaml"))
    parser.add_argument("--states", default="", help="also write one pose_check state file per stop into this folder")
    args = parser.parse_args()
    planner = base.Planner(args.map)
    ring = Ring(planner)
    rows = [place_cell(ring, *cell) for cell in ring_cells()]
    turns = turn_clearance(rows)

    print("cell    park           centre (x, y)    size     ahead   left    out    hover  cup hdg  margin  drift  turn")
    for r in rows:
        sx, sy = size_of(r["rotated"])
        head = (f"{r['name']}  {r['park']:<13}  ({r['centre'][0]:+.3f}, {r['centre'][1]:+.3f})  "
                f"{sx * 1000:.0f}x{sy * 1000:.0f}  {r['ahead']:.4f} {r['left']:+.3f}")
        if not r["ok"]:
            print(head + "   NO SOLUTION")
            continue
        d, near = turns[rows.index(r)]
        print(head + f"  {r['outward_mm']:3.0f}mm  +{r['dz'] * 100:.0f} cm  {r['heading']:+6.1f}  {r['margin_deg']:5.1f}°"
              f"  {r['drift_mm']:3.1f}mm  {d * 100:+.1f} cm ({near})")
    print("gaps between neighbours: " + ", ".join(f"{a}-{b} {g * 100:.1f} cm" for a, b, g in gaps(rows)))
    if any(d < TURN_MARGIN - 1e-6 for d, _ in turns):
        print(f"WARNING: a stop has less than {TURN_MARGIN * 100:.0f} cm to turn in place (column 'turn')")

    slots = []
    for r in rows:
        if not r["ok"]:
            continue
        sx, sy = size_of(r["rotated"])
        px, py, pyaw = r["park_pose"]
        slots.append({
            "slot": int(r["name"].split("_")[1]), "name": r["name"], "park": r["park"],
            "dock": {"x": px, "y": py, "yaw_deg": round(math.degrees(pyaw), 3)},
            "carton": {"centre": [r["centre"][0], r["centre"][1]], "size": [sx, sy, CARTON[2]]},
            "hover_above_place_m": r["dz"], "cup_heading_chassis_deg": round(r["heading"], 2),
            "joint_margin_deg": round(r["margin_deg"], 1), "descent_drift_mm": round(r["drift_mm"], 1),
            "joints_note": "lift m, waist pitch deg, waist yaw deg, J1..J7 deg",
            "poses": poses_of(r),
        })
    Path(args.yaml).write_text(yaml.safe_dump(
        {"layer": 1, "pattern": "ring8 compact (2 cm gaps, as close to the centre as reachable)", "torso": "upright, waist pitch only on the final descent", "slots": slots},
        allow_unicode=True, sort_keys=False))
    print(f"wrote {args.yaml}")

    if args.states:
        write_states(args.states, slots)
    return 0 if all(r["ok"] for r in rows) else 2


def write_states(folder, slots):
    """One pose_check state file per stop: the chassis at the stop, the ring cartons placed before, the target."""
    from wheel_robot_stack.retarget_stack import SIM_NAMES, SUCTION, POSES as P

    by_name = {p[0]: p for p in P}
    names = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"] + ARM
    Path(folder).mkdir(parents=True, exist_ok=True)
    for i, slot in enumerate(slots):
        d = slot["dock"]
        base_txt = f"{d['x']},{d['y']},{d['yaw_deg']}"
        seq = [(n, v) for n, v in slot["poses"].items()]
        reset = by_name["复位姿态"]
        seq.append(("复位姿态", [reset[1], reset[2], reset[3], *reset[4]]))
        states = []
        for n, v in seq:
            q = [float(v[0]), math.radians(v[1]), math.radians(v[2])] + [math.radians(a) for a in v[3:]]
            states.append({"name": SIM_NAMES.get(n, n), "description": n, "joints": [round(a, 6) for a in q],
                           "base": base_txt, "suction": SUCTION.get(n)})
        doc = {"stop": slot["park"], "joint_names": names,
               "cartons": [{"name": s["name"], "centre": s["carton"]["centre"], "size": s["carton"]["size"]}
                           for s in slots[:i]],
               "target": {"name": slot["name"], "centre": slot["carton"]["centre"], "size": slot["carton"]["size"]},
               "states": states}
        path = Path(folder) / f"{slot['slot']:02d}_{slot['park']}.yaml"
        path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))
    print(f"wrote {len(slots)} state files to {folder}")


if __name__ == "__main__":
    sys.exit(main())
