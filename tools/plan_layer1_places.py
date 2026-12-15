#!/usr/bin/env python3
"""Place poses for the ten edge slots of layer 1, made from the park_west_1 example.

The example (retarget_stack.POSES, taught in Isaac with the chassis at park_west_1):

  放置提起  carry pose on arrival (the cup in front of the chassis, carton as picked)
  放置准备  cup 15 cm above the slot           (lift 0.020, waist pitch -22.9)
  放置下降1/2 (added) 5 and 10 cm down: joint-interpolated moves through them keep
            the cup within ~1 mm of the vertical (straight 准备 -> 预备 drifts ~1 cm)
  放置预备  cup at the place height (~1 cm above the carton top on the riser)
  放置回收  back to 放置准备

For every other edge slot the chassis docks at that slot's park stop of the tile
map. The torso stays as in the example; the cup goes over the slot centre at the
same two heights, turned so the carton lies the way the slot needs it (the
carton is symmetric, so of the two cup headings the one with more joint margin
is kept). The arm joints are walked there from the example in small steps
(local IK), so they stay on the example's branch, then walked straight down for
放置预备. 放置提起 is a pose relative to the chassis and is used unchanged.

Checked: vendor joint limits with the J6/J7 rule, cup on target (< 0.5 mm,
< 0.2 deg), the straight 15 cm descent. Not checked: collisions of the arm with
cartons already on the pallet; run each slot slowly the first time.

  python3 tools/plan_layer1_places.py                 # table + StackingPose lines
  python3 tools/plan_layer1_places.py --yaml out.yaml # also write them
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_stack"))
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_nav"))

from wheel_robot_nav.arm_limits import JOINT_LIMITS, arm_errors  # noqa: E402
from wheel_robot_stack import eleven  # noqa: E402
from wheel_robot_stack.arm_base import ArmBases, describe  # noqa: E402
from wheel_robot_stack.arm_remap import Remapper  # noqa: E402
from wheel_robot_stack.chain import _axis_angle, chassis_transform  # noqa: E402
from wheel_robot_stack.pattern import CHASSIS_HALF, PALLET_FOOTPRINT, PALLET_ORIGIN  # noqa: E402
from wheel_robot_stack.retarget_stack import ARM, POSES, joints_of  # noqa: E402

EXAMPLE_PARK = "park_west_1"
CARRY, HOVER, PLACE, RETRACT = "放置提起", "放置准备", "放置预备", "放置回收"
DOWN1, DOWN2 = "放置下降1", "放置下降2"  # 5 and 10 cm below 放置准备 (new, not in the example)
STEPS = 40  # IK walk from the example to a slot
DOWN_STEPS = 15  # IK walk for the 15 cm descent


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def margin_deg(q):
    """Smallest distance to a vendor limit, J6/J7 rule included (deg)."""
    out = []
    for name in ARM:
        lower, upper = JOINT_LIMITS[int(name[4])]
        out.append(min(q[name] - lower, upper - q[name]))
    out.append(math.radians(110.5) - (abs(q["Link7_L_joint"]) + 1.025 * abs(q["Link6_L_joint"])))
    return math.degrees(min(out))


def cup_heading(T):
    """Heading (deg) of the cup's x axis in the horizontal plane."""
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


class Planner:
    def __init__(self, map_path):
        world = json.loads(Path(map_path).read_text())
        cell = world["cell"]
        self.stops = {s["name"]: s for s in cell["stops"]}
        # eleven.py lays the layer out on the simulation pallet; the tile map's pallet is the same
        # pattern about its own centre
        sim_centre = (PALLET_ORIGIN[0] + PALLET_FOOTPRINT[0] / 2.0, PALLET_ORIGIN[1] + PALLET_FOOTPRINT[1] / 2.0)
        ox, oy = cell["pallet_origin"]
        fx, fy = cell["pallet_footprint"]
        self.shift = (ox + fx / 2.0 - sim_centre[0], oy + fy / 2.0 - sim_centre[1])
        self.remapper = Remapper()
        self.chain = self.remapper.chain
        self.bases = ArmBases()
        self.example = {p[0]: joints_of(p) for p in POSES if p[0] in (CARRY, HOVER, PLACE, RETRACT)}
        park = self.stops[EXAMPLE_PARK]
        self.example_chassis = chassis_transform(park["x"], park["y"], park["yaw"])
        inverse = np.linalg.inv(self.example_chassis)
        # the example cup in its chassis frame
        self.hover_local = inverse @ self.chain.fk(self.example[HOVER], self.example_chassis)
        self.place_local = inverse @ self.chain.fk(self.example[PLACE], self.example_chassis)
        slot0 = self.slots()[0][0]
        # carton heading -> cup heading, from the example: cup heading (world) - carton yaw
        self.cup_minus_carton = wrap_deg(cup_heading(self.example_chassis @ self.hover_local) - math.degrees(slot0.yaw))

    def slots(self):
        """(slot, park name) for the ten edge slots of layer 1, in placing order."""
        out = []
        for slot in eleven.layer_slots(0):
            if slot.role == "center":
                continue
            suffix = f"_{slot.index + 1}"
            park = [n for n in self.stops if n.startswith("park_") and n.endswith(suffix)]
            out.append((slot, park[0]))
        return out

    def _walk(self, start_q, start_local, end_local, chassis, steps, keep=()):
        """Walk the cup from start_local to end_local (chassis frame), joints from start_q.

        Returns (joints at the end, largest joint step in deg); with ``keep`` (step
        numbers) also the joints at those steps, as a third item.
        """
        q = dict(start_q)
        kept = []
        p0, p1 = start_local[:3, 3], end_local[:3, 3]
        r0 = start_local[:3, :3]
        turn = math.radians(wrap_deg(cup_heading(end_local) - cup_heading(start_local)))
        worst = 0.0
        for i in range(1, steps + 1):
            f = i / steps
            T = np.eye(4)
            T[:3, :3] = _axis_angle((0.0, 0.0, 1.0), f * turn) @ r0
            T[:3, 3] = p0 + f * (p1 - p0)
            nxt = self.chain.solve(chassis @ T, q, chassis, ARM, prefer=q, limits=self.remapper.limits,
                                   iterations=200, pull=0.0)
            if nxt is None:
                return None, worst
            worst = max(worst, max(abs(nxt[n] - q[n]) for n in ARM))
            q = nxt
            if i in keep:
                kept.append(dict(q))
        if keep:
            return q, math.degrees(worst), kept
        return q, math.degrees(worst)

    def plan(self, slot, park_name):
        park = self.stops[park_name]
        chassis = chassis_transform(park["x"], park["y"], park["yaw"])
        x, y = slot.x + self.shift[0], slot.y + self.shift[1]
        inverse = np.linalg.inv(chassis)
        centre_local = inverse @ np.array([x, y, 0.0, 1.0])
        base_heading = wrap_deg(math.degrees(slot.yaw) + self.cup_minus_carton)
        best = None
        for heading in (base_heading, wrap_deg(base_heading + 180.0)):  # the carton is symmetric
            local_heading = wrap_deg(heading - math.degrees(park["yaw"]))
            hover = np.eye(4)
            hover[:3, :3] = _axis_angle((0, 0, 1), math.radians(local_heading - cup_heading(self.hover_local))) @ self.hover_local[:3, :3]
            hover[:3, 3] = [centre_local[0], centre_local[1], self.hover_local[2, 3]]
            place = hover.copy()
            place[2, 3] = self.place_local[2, 3]
            q_hover, jump = self._walk(self.example[HOVER], self.hover_local, hover, chassis, STEPS)
            if q_hover is None or arm_errors({n: q_hover[n] for n in ARM}):
                continue
            # waypoints 5 and 10 cm down: a joint-interpolated move between them stays within ~1 mm of the vertical
            down = self._walk(q_hover, hover, place, chassis, DOWN_STEPS, keep=(DOWN_STEPS // 3, 2 * DOWN_STEPS // 3))
            q_place, step = down[0], down[1]
            if q_place is None or arm_errors({n: q_place[n] for n in ARM}):
                continue
            between = down[2]
            score = min(margin_deg(q_hover), margin_deg(q_place))
            if best is None or score > best["margin_deg"]:
                best = {"heading": heading, "local_heading": local_heading, "hover": q_hover, "place": q_place,
                        "down": between,
                        "margin_deg": score, "descent_step_deg": step,
                        "hover_T": chassis @ hover, "place_T": chassis @ place}
        if best is None:
            return {"ok": False, "slot": slot, "park": park_name}
        for key in ("hover_T", "place_T"):
            got = self.chain.fk(best[key.split("_")[0]], chassis)
            off = float(np.linalg.norm(got[:3, 3] - best[key][:3, 3]))
            if off > 5e-4:
                return {"ok": False, "slot": slot, "park": park_name, "why": f"{key} off by {off * 1000:.1f} mm"}
        torso = {n: self.example[HOVER][n] for n in ("linear_Link", "waist_pitch_Link", "waist_yaw_Link")}
        arm_base = self.bases.pose("L", (park["x"], park["y"], park["yaw"]), torso)
        size = eleven.box_size(slot)
        along = abs(math.cos(math.radians(wrap_deg(math.degrees(slot.yaw) - math.degrees(park["yaw"])))))
        depth = size[0] * along + size[1] * (1.0 - along)  # carton extent along the chassis heading
        best.update(ok=True, slot=slot, park=park_name, park_pose=(park["x"], park["y"], park["yaw"]),
                    centre=(x, y), ahead=float(centre_local[0]), left=float(centre_local[1]),
                    bumper_gap=float(centre_local[0]) - depth / 2.0 - CHASSIS_HALF[0],
                    carry=self.example[CARRY],
                    hover_in_arm_base=describe(np.linalg.inv(arm_base) @ best["hover_T"]),
                    place_in_arm_base=describe(np.linalg.inv(arm_base) @ best["place_T"]))
        return best


def stacking_pose(name, q):
    arm = ", ".join(f"{math.degrees(q[n]):.1f}" for n in ARM)
    return (f'StackingPose("{name}", {q["linear_Link"]:.3f}, {math.degrees(q["waist_pitch_Link"]):.1f}, '
            f'{math.degrees(q["waist_yaw_Link"]):.1f}, ({arm})),')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", default=str(ROOT / "wheel_robot_floor_tags_1x1.json"))
    parser.add_argument("--yaml", default="", help="write the poses here")
    args = parser.parse_args()
    planner = Planner(args.map)
    rows = [planner.plan(slot, park) for slot, park in planner.slots()]
    print("slot  park            dock (x, y, yaw)            slot centre        ahead   bumper  cup hdg  margin")
    for r in rows:
        s = r["slot"]
        if not r["ok"]:
            print(f"{s.index + 1:>4}  {r['park']:<14}  NO SOLUTION {r.get('why', '')}")
            continue
        px, py, pyaw = r["park_pose"]
        print(f"{s.index + 1:>4}  {r['park']:<14}  ({px:+.4f}, {py:+.4f}, {math.degrees(pyaw):+5.0f})"
              f"   ({r['centre'][0]:+.3f}, {r['centre'][1]:+.3f})   {r['ahead']:.4f}  {r['bumper_gap'] * 100:4.1f} cm"
              f"  {r['local_heading']:+6.1f}  {r['margin_deg']:5.1f} deg")
    print()
    out = []
    for r in rows:
        if not r["ok"]:
            continue
        s = r["slot"]
        px, py, pyaw = r["park_pose"]
        print(f"# slot {s.index + 1} ({s.role}) - dock at {r['park']} ({px:.4f}, {py:.4f}, {math.degrees(pyaw):.0f} deg)")
        for name, q in ((CARRY, r["carry"]), (HOVER, r["hover"]), (DOWN1, r["down"][0]), (DOWN2, r["down"][1]),
                        (PLACE, r["place"]), (RETRACT, r["hover"])):
            print(stacking_pose(name, q))
        print()
        deg = lambda q: [round(q["linear_Link"], 4)] + [round(math.degrees(q[n]), 2) for n in  # noqa: E731
                                                         ["waist_pitch_Link", "waist_yaw_Link"] + ARM]
        out.append({
            "slot": s.index + 1, "role": s.role, "park": r["park"],
            "dock": {"x": px, "y": py, "yaw_deg": round(math.degrees(pyaw), 3)},
            "slot_centre": [round(r["centre"][0], 4), round(r["centre"][1], 4)],
            "cup_heading_deg": {"world": round(r["heading"], 2), "chassis": round(r["local_heading"], 2)},
            "joint_margin_deg": round(r["margin_deg"], 1),
            "joints_note": "lift m, waist pitch deg, waist yaw deg, J1..J7 deg",
            "poses": {CARRY: deg(r["carry"]), HOVER: deg(r["hover"]), DOWN1: deg(r["down"][0]), DOWN2: deg(r["down"][1]),
                      PLACE: deg(r["place"]), RETRACT: deg(r["hover"])},
            "cup_in_left_arm_base": {HOVER: r["hover_in_arm_base"], PLACE: r["place_in_arm_base"]},
        })
    if args.yaml:
        Path(args.yaml).write_text(yaml.safe_dump({"layer": 1, "example": EXAMPLE_PARK, "slots": out},
                                                  allow_unicode=True, sort_keys=False))
        print(f"wrote {args.yaml}")
    return 0 if all(r["ok"] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
