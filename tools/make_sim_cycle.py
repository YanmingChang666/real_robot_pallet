#!/usr/bin/env python3
"""One left_arm_states file for the whole first layer: pick at ``pickup``, place at each slot's park.

For every slot (1..10, the centre excluded) the cycle is

    pickup:  standby, pick_ready .. pick_raise, carry          (retarget_stack POSES)
    park:    place_arrive, place_hover, place_down_5cm, place_down_10cm, place,
             place_retract, reset                              (config/layer1_place_poses.yaml)

State names get the slot in front (``s02_place_hover``) so all 150 fit one file;
each state's ``base`` is its stop name, so wheel_robot_moveit's left_arm_states
drives the simulated chassis there before it moves the arm. The joints are the
taught / planned ones for the stop itself (nothing to re-solve in simulation:
tile_nav stops within left_arm_states' 3 cm / 3 deg).

    python3 tools/make_sim_cycle.py                       # retarget_out/sim_cycle_layer1.yaml
    python3 tools/make_sim_cycle.py --slots 1,2,9 --out retarget_out/try.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_stack"))
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_nav"))

from wheel_robot_stack.arm_remap import GROUP, default_map, stop_lookup  # noqa: E402
from wheel_robot_stack.retarget_stack import SIM_NAMES, SUCTION, _default_layer, joints_of, load_layer, poses_at  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slots", default="1,2,3,4,5,6,7,8,9,10", help="slot numbers in order (1-based)")
    parser.add_argument("--layer", default="", help="place poses per park (default config/layer1_place_poses.yaml)")
    parser.add_argument("--out", default=str(ROOT / "retarget_out" / "sim_cycle_layer1.yaml"))
    args = parser.parse_args()
    stops = stop_lookup(default_map())
    layer = load_layer(args.layer or _default_layer())
    parks = {int(name.rsplit("_", 1)[1]): name for name in stops if name.startswith("park_")}
    states, cycle = [], []
    for slot in (int(s) for s in args.slots.split(",")):
        park = parks[slot]
        names = []
        for stop in ("pickup", park):
            poses, _note = poses_at(stop, layer)
            for pose, _fixed in poses:
                q = joints_of(pose)
                name = f"s{slot:02d}_{SIM_NAMES.get(pose[0], pose[0])}"
                entry = {"name": name, "description": f"slot {slot}: {pose[0]} at {stop}",
                         "joints": [round(float(q[n]), 6) for n in GROUP], "base": stop}
                if pose[0] in SUCTION:
                    entry["suction"] = SUCTION[pose[0]]
                states.append(entry)
                names.append(name)
        cycle.append({"slot": slot, "carton": slot - 1, "park": park, "states": names})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# First layer, slot by slot: pick at pickup, place at the slot's park (tools/make_sim_cycle.py).\n"
        "# Step it in Isaac with tools/sim_cycle.py, or by hand with left_arm_states (n = next state).\n"
    )
    out.write_text(header + yaml.safe_dump({"joint_names": list(GROUP), "cycle": cycle, "states": states},
                                           allow_unicode=True, sort_keys=False))
    print(f"wrote {out}: {len(cycle)} slots, {len(states)} states")
    for c in cycle:
        print(f"  slot {c['slot']:2d}: carton box_{c['carton']}, pickup -> {c['park']} ({len(c['states'])} states)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
