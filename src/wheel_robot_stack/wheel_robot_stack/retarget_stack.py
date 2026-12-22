"""Re-solve the taught stacking poses for where the chassis really stopped.

The poses (POSES, taught in Isaac) fall in three kinds:

* pick poses (拿料准备 .. 拿料提起): the cup is on the stand, taught with the
  chassis at the ``pickup`` stop;
* place poses (放置准备, 放置预备, 放置回收, and 放置下降1/2 when a layer file is
  given): the cup is over a pallet slot, taught with the chassis at that slot's
  park (the built-in ones at ``park_west_1``; ``--layer`` takes the other
  slots from tools/plan_layer1_places.py's YAML);
* poses relative to the chassis (待机姿态, 运输姿态, 放置提起, 复位姿态): nothing
  in the world to hold, so they are printed as taught.

At a stop only that stop's world poses are re-solved: the cup keeps its world
pose, the torso (lift, waist pitch, waist yaw) stays as taught, and the seven
arm joints are solved again for the measured base_link. A pose that cannot be
re-solved within the vendor limits keeps its taught joints and says why. The
cup is also written in the real ``left_arm_base``.

Live (no arguments): wait for the navigator to arrive at a stop
(``/apriltag/nav_status`` ``{"event": "arrived", "goal": ...}``), ask
apriltag_stop_localize for the precise pose (``/apriltag/localize_stop`` ->
``/apriltag/stop_pose``), check the chassis is in position (``--max-offset-mm``
30, ``--max-yaw-deg`` 2 from the stop, the simulation's base tolerance), then
re-solve that stop's poses. Without an answer in ``--localize-timeout`` s the
navigator's estimate is used and said so (``--no-fallback``: no joints).
A stop_pose requested by hand is handled the same way. After the waist has
finished the move, publish ``/retarget_stack/recompute`` (optional pose name).
The node reads ``waist_pitch_Link`` and ``waist_yaw_Link`` from ``/joint_states``,
takes the difference from the taught waist of that pose, and solves the arm
again so the cup stays on the world target under the waist that was reached.
Lift stays the taught value. Empty data picks the pose whose taught waist is
closest to the feedback.

Cartesian values, all in the real ``left_arm_base`` of that pose's torso (the
base moves with the lift and the waist, so they are given per pose):

* ``cup``: the suction-cup contact point (URDF ``suction_tcp_L``, the cup face;
  its z axis points out of the cup, down onto the carton), xyz m + rpy deg + quaternion;
* ``carton``: the carton the stop works on - at ``pickup`` the one on the stand,
  at a park the slot of the layer file - its centre and the centre of its top
  face (where the cup seals), plus its size along the world axes.

The world-fixed poses give the cup where the plan wants it, for the measured
chassis; the joints are kept next to them. ``--all`` writes them for every
stop of the layer file (and pickup) at the nominal stop pose, without driving.

Out: the text on ``/retarget_stack/poses``, JSON on ``/retarget_stack/joints``,
a CSV of the Cartesian values and joints per pose (``<stop>_<time>_cartesian.csv``),
and a state file for the simulation in ``--out-dir`` (retarget_out/), in the
format of wheel_robot_moveit's left_arm_states, each state with ``base`` = the
measured chassis pose. ``--verify`` checks every pose for collisions and limits
with the simulation's MoveIt (``/check_state_validity``; the scene is what the
simulation's left_arm_states loaded).

    cd /home/nvidia/CYM/real_robot_pallet && source install/setup.bash
    ros2 run wheel_robot_stack retarget_stack                 # robot: follow the navigator
    ros2 run wheel_robot_stack retarget_stack --once
    # simulation PC, with the numbers the robot printed ("离线复算" line):
    ros2 run wheel_robot_stack retarget_stack --stop park_far_2 --measured=-0.1660,1.0285,-89.7 --verify
    ros2 run wheel_robot_stack left_arm_states --ros-args -p states_file:=$PWD/retarget_out/park_far_2_<time>.yaml

``--measured`` is base_link in the world (x, y, yaw_deg); ``--offset`` is ahead,
left, yaw_deg from ``--stop`` (the ``offset`` field of /apriltag/stop_pose).
The place poses of the other slots come from config/layer1_place_poses.yaml
(``--layer`` for another file). /apriltag/odom is not used: it is the
navigation estimate and changes while the chassis drives.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np

from wheel_robot_stack.arm_base import ArmBases, describe
from wheel_robot_stack.arm_remap import Remapper, default_map, from_offset, parse_pose, stop_lookup
from wheel_robot_stack.chain import chassis_transform

# name, lift_m, waist_pitch_deg, waist_yaw_deg, J1..J7 deg. Taught in simulation.
POSES = (
    ("待机姿态", 0.020, 0.00, 0.0, (68.2, 59.9, -18.3, -134.0, 25.4, -34.3, -17.1)),
    ("拿料准备", 0.400, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("拿料预备", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("拿料靠近", 0.135, -22.9, 0.0, (-18.7, -89.9, 34.9, -53.1, 4.4, -34.8, -52.5)),
    ("拿料接触", 0.135, -22.9, 0.0, (-13.3, -92.8, 36.6, -46.0, 7.7, -36.1, -48.7)),
    ("拿料抬升", 0.135, -22.9, 0.0, (-17.6, -90.5, 35.2, -51.8, 5.1, -35.0, -51.7)),
    ("拿料提起", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    # same carton position as first taught, cup turned 180 deg: J5 moves 41 deg from the pick instead of 127
    ("运输姿态", 0.400, -22.9, 0.00, (-29.6, -31.8, 118.7, -122.0, 34.7, 35.4, 4.2)),
    ("放置提起", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("放置准备", 0.020, -22.9, 0.00, (-28.7, -90.3, 50.7, -90.0, 90.1, -39.3, 5.9)),
    ("放置预备", 0.020, -22.9, 0.00, (-2.8, -99.2, 59.8, -58.7, 98.5, -30.5, 11.2)),
    ("放置回收", 0.020, -22.9, 0.00, (-28.7, -90.3, 50.7, -90.0, 90.1, -39.3, 5.9)),
    ("复位姿态", 0.020, 0.00, 0.0, (68.2, 59.9, -18.3, -134.0, 25.4, -34.3, -17.1)),
)

ARM = [f"Link{i}_L_joint" for i in range(1, 8)]
TORSO = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]


def joints_of(pose):
    """Taught joints in radians. Torso angles in the tuple are degrees; lift is metres."""
    _name, lift, pitch_deg, yaw_deg, arm_deg = pose
    values = {
        "linear_Link": float(lift),
        "waist_pitch_Link": math.radians(pitch_deg),
        "waist_yaw_Link": math.radians(yaw_deg),
    }
    values.update({name: math.radians(deg) for name, deg in zip(ARM, arm_deg)})
    return values


def _fmt(values):
    arm = ", ".join(f"{math.degrees(values[name]):.1f}" for name in ARM)
    return (
        f"{values['linear_Link']:.3f}, {math.degrees(values['waist_pitch_Link']):.2f}, "
        f"{math.degrees(values['waist_yaw_Link']):.2f}, ({arm})"
    )


PICK = ("拿料准备", "拿料预备", "拿料靠近", "拿料接触", "拿料抬升", "拿料提起")
PLACE = ("放置准备", "放置下降1", "放置下降2", "放置预备", "放置回收")
PICK_STOP = "pickup"
PLACE_STOP = "park_west_1"  # where the built-in place poses were taught


class LayerPoses(dict):
    """{park name: [pose tuple, ...]}; ``cartons``: {park name: {"centre", "size", "bottom"}} (world, m).

    ``travel``: {pose name: pose tuple}, the layer's own 运输姿态 / 复位姿态 where the taught ones drive too low.
    """

    cartons = None
    travel = None


def load_layer(path):
    """{park name: [(name, lift, pitch_deg, yaw_deg, (J1..J7 deg)), ...]} from a planner's layer YAML.

    plan_layer1_places, plan_ring8 and plan_seven (seven_layerN_place_poses.yaml) files all work;
    the carton of each park (when the file has it) is kept in ``.cartons``.
    """
    import yaml

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    out = LayerPoses()
    out.cartons = {}
    out.travel = {name: (name, float(v[0]), float(v[1]), float(v[2]), tuple(float(a) for a in v[3:]))
                  for name, v in (data.get("travel") or {}).items()}
    for slot in data.get("slots", []):
        poses = []
        for name, values in slot["poses"].items():
            poses.append((name, float(values[0]), float(values[1]), float(values[2]), tuple(float(v) for v in values[3:])))
        out[slot["park"]] = poses
        carton = slot.get("carton")
        if carton:
            out.cartons[slot["park"]] = {"centre": [float(v) for v in carton["centre"][:2]],
                                         "size": [float(v) for v in carton["size"]],
                                         "bottom": float(carton.get("bottom_z_above_riser", 0.0))}
        elif "slot_centre" in slot:  # plan_layer1_places: the 11-box pattern, edge cartons 300 x 400
            yaw = float(slot.get("cup_heading_deg", {}).get("world", 0.0))
            size = [0.30, 0.40, 0.10] if abs(math.sin(math.radians(yaw))) < 0.5 else [0.40, 0.30, 0.10]
            out.cartons[slot["park"]] = {"centre": [float(v) for v in slot["slot_centre"]], "size": size, "bottom": 0.0}
    return out


_CELL = {}


def cell_of(map_path=None):
    """The tile map's ``cell`` (stand, riser, ...), read once."""
    import json

    path = map_path or default_map()
    if path not in _CELL:
        with open(path, encoding="utf-8") as handle:
            _CELL[path] = json.load(handle)["cell"]
    return _CELL[path]


def carton_at(stop, layer=None, cell=None):
    """World 4x4 of the carton's centre (axes along the world) and its size, or (None, None).

    pickup: the carton on the stand (400 mm along x); a park: its slot in the layer file.
    """
    cell = cell or cell_of()
    if stop == PICK_STOP:
        sx, sy = cell["stand_xy"]
        size = [0.40, 0.30, 0.10]
        z = float(cell["stand_size"][2]) + size[2] / 2.0
        return _translation(sx, sy, z), size
    carton = (getattr(layer, "cartons", None) or {}).get(stop)
    if not carton:
        return None, None
    size = carton["size"]
    z = float(cell["riser"]["top_z"]) + carton["bottom"] + size[2] / 2.0
    return _translation(carton["centre"][0], carton["centre"][1], z), size


def _translation(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def poses_at(stop, layer=None):
    """The poses of a stop: [(pose tuple, world-fixed?)], and a note on where they come from."""
    by_name = {p[0]: p for p in POSES}
    if layer is not None:
        by_name.update(getattr(layer, "travel", None) or {})  # held while driving past this layer's stack
    if stop == PICK_STOP:
        # standby -> pick -> carry; the carry pose is held while driving to the park
        seq = [by_name["待机姿态"]] + [by_name[n] for n in PICK] + [by_name["运输姿态"]]
        return [(p, p[0] in PICK) for p in seq], "pick poses re-solved; standby / carry are relative to the chassis"
    reset = [by_name["复位姿态"]]  # after the place, still at the park
    if layer and stop in layer:
        return [(p, p[0] in PLACE) for p in layer[stop] + reset], f"place poses for {stop} from the layer file"
    if stop == PLACE_STOP:
        place = [p for p in POSES if p[0] in PLACE or p[0] == "放置提起"] + reset
        return [(p, p[0] in PLACE) for p in place], f"built-in place poses (taught at {PLACE_STOP})"
    return [], f"no poses for '{stop}' (built-in: {PICK_STOP}, {PLACE_STOP}; others need --layer)"


def retarget(stop, reference, measured, layer=None, remapper=None, bases=None, torso_of=None):
    """One dict per pose of ``stop``: world cup, cup in the real arm base, joints to command.

    ``reference`` is where the chassis stood when the poses were taught (the stop).
    ``torso_of(pose)`` gives the body joints to lock (the waist that was actually reached).
    """
    remapper = remapper or Remapper()
    bases = bases or ArmBases()
    poses, note = poses_at(stop, layer)
    carton, size = carton_at(stop, layer)
    rows = []
    for pose, world_fixed in poses:
        preset = joints_of(pose)
        if world_fixed:
            cup = remapper.chain.fk(preset, chassis_transform(*reference))
            torso = torso_of(pose) if torso_of else None
            solved, problem = remapper.remap(preset, reference, measured, torso=torso)
        else:
            # held relative to the chassis: same joints wherever it stopped
            solved, problem = preset, ""
            cup = remapper.chain.fk(preset, chassis_transform(*measured))
        torso = {n: solved[n] for n in TORSO}
        to_base = np.linalg.inv(bases.pose("L", measured, torso))
        local = to_base @ cup
        box = None
        if carton is not None:
            top = carton.copy()
            top[2, 3] += size[2] / 2.0
            box = {"centre": describe(to_base @ carton), "top_contact": describe(to_base @ top)["xyz"],
                   "size": [round(v, 4) for v in size]}
        rows.append({
            "carton": box,
            "name": pose[0],
            "ok": problem == "",
            "why": problem,
            "world_fixed": world_fixed,
            "world": describe(cup),
            "in_arm_base": describe(local),
            "joints": solved if problem == "" else preset,
            "preset": preset,
        })
    return rows, note


def render(stop, measured, rows, note=""):
    """Text block: cup in the real left_arm_base, then the joints to command."""
    lines = [f"{stop}  定位 ({measured[0]:.4f}, {measured[1]:.4f}, {math.degrees(measured[2]):.3f}°)  {note}"]
    for row in rows:
        cup = row["in_arm_base"]
        x, y, z = cup["xyz"]
        roll, pitch, yaw = cup["rpy_deg"]
        if not row["world_fixed"]:
            tag = "  # 相对底盘，按示教"
        elif row["ok"]:
            tag = ""
        else:
            tag = f"  # 保持示教关节：{row['why']}"
        lines.append(f"{row['name']}   吸盘 xyz ({x:.4f}, {y:.4f}, {z:.4f})  rpy ({roll:.2f}, {pitch:.2f}, {yaw:.2f})")
        if row.get("carton"):
            bx, by, bz = row["carton"]["centre"]["xyz"]
            tx, ty, tz = row["carton"]["top_contact"]
            lines.append(f"  箱子 中心 ({bx:.4f}, {by:.4f}, {bz:.4f})  顶面吸附点 ({tx:.4f}, {ty:.4f}, {tz:.4f})")
        lines.append(f"  StackingPose(\"{row['name']}\", {_fmt(row['joints'])}),{tag}")
        lines.append("")
    return "\n".join(lines)


# ascii names for the simulation's left_arm_states ("<n> | <name>" in its terminal)
SIM_NAMES = {
    "待机姿态": "standby", "拿料准备": "pick_ready", "拿料预备": "pick_hover", "拿料靠近": "pick_approach",
    "拿料接触": "pick_contact", "拿料抬升": "pick_lift", "拿料提起": "pick_raise", "运输姿态": "carry",
    "放置提起": "place_arrive", "放置准备": "place_hover", "放置下降1": "place_down_5cm",
    "放置下降2": "place_down_10cm", "放置预备": "place", "放置回收": "place_retract", "复位姿态": "reset",
    # plan_seven, layers above the third: lift raised with the arm tucked, then lowered folded
    "放置升高": "place_raise", "复位升高": "reset_raise",
}
SUCTION = {"拿料接触": "on", "放置预备": "off"}  # switch the vacuum after reaching these


def in_position(stop_pose, measured, max_offset_m, max_yaw_deg):
    """(ok, text): the measured chassis close enough to the stop for the re-solved joints."""
    c, s = math.cos(stop_pose[2]), math.sin(stop_pose[2])
    dx, dy = measured[0] - stop_pose[0], measured[1] - stop_pose[1]
    ahead, left = c * dx + s * dy, -s * dx + c * dy
    turn = math.degrees(math.atan2(math.sin(measured[2] - stop_pose[2]), math.cos(measured[2] - stop_pose[2])))
    text = f"offset ahead {ahead * 1000:+.1f} mm, left {left * 1000:+.1f} mm, yaw {turn:+.2f} deg"
    ok = math.hypot(ahead, left) <= max_offset_m and abs(turn) <= max_yaw_deg
    return ok, text


def sim_states(stop, measured, rows, source):
    """left_arm_states YAML (simulation, wheel_robot_moveit) for these rows, chassis at ``measured``."""
    from wheel_robot_stack.arm_remap import GROUP

    base = f"{measured[0]:.4f},{measured[1]:.4f},{math.degrees(measured[2]):.3f}"
    states = []
    for row in rows:
        entry = {
            "name": SIM_NAMES.get(row["name"], row["name"]),
            "description": f"{row['name']} at {stop} ({'re-solved' if row['world_fixed'] and row['ok'] else 'as taught'})",
            "joints": [round(float(row["joints"][n]), 6) for n in GROUP],
            "base": base,
        }
        if row["name"] in SUCTION:
            entry["suction"] = SUCTION[row["name"]]
        states.append(entry)
    return {"joint_names": list(GROUP), "source": source, "stop": stop, "states": states}


CSV_FIELDS = (
    ["stop", "pose", "sim_name", "ok", "world_fixed", "chassis_x", "chassis_y", "chassis_yaw_deg",
     "cup_x", "cup_y", "cup_z", "cup_roll_deg", "cup_pitch_deg", "cup_yaw_deg", "cup_qx", "cup_qy", "cup_qz", "cup_qw",
     "carton_x", "carton_y", "carton_z", "carton_roll_deg", "carton_pitch_deg", "carton_yaw_deg",
     "carton_top_x", "carton_top_y", "carton_top_z", "carton_size_x", "carton_size_y", "carton_size_z",
     "lift_m", "waist_pitch_deg", "waist_yaw_deg"] + [f"J{i}_deg" for i in range(1, 8)]
)


def cartesian_rows(stop, measured, rows):
    """One flat dict per pose (CSV_FIELDS): cup and carton in left_arm_base (m, deg), torso and arm joints."""
    out = []
    for row in rows:
        cup = row["in_arm_base"]
        box = row.get("carton") or {}
        centre = box.get("centre") or {"xyz": [""] * 3, "rpy_deg": [""] * 3}
        q = row["joints"]
        values = [stop, row["name"], SIM_NAMES.get(row["name"], row["name"]), row["ok"], row["world_fixed"],
                  round(measured[0], 4), round(measured[1], 4), round(math.degrees(measured[2]), 3),
                  *cup["xyz"], *cup["rpy_deg"], *cup["quat_xyzw"],
                  *centre["xyz"], *centre["rpy_deg"], *(box.get("top_contact") or [""] * 3), *(box.get("size") or [""] * 3),
                  round(q["linear_Link"], 4), round(math.degrees(q["waist_pitch_Link"]), 3),
                  round(math.degrees(q["waist_yaw_Link"]), 3)] + [round(math.degrees(q[n]), 3) for n in ARM]
        out.append(dict(zip(CSV_FIELDS, values)))
    return out


def write_cartesian_csv(path, table):
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(table)
    return path


def write_sim_yaml(path, data):
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Written by retarget_stack for {data['stop']} ({data['source']}).\n"
        "# Simulation check (wheel_robot_moveit, Isaac + MoveIt running):\n"
        f"#   ros2 run wheel_robot_stack left_arm_states --ros-args -p states_file:={path.resolve()}\n"
        "# base = the measured real chassis pose: tile_nav drives the simulated chassis there first.\n"
    )
    path.write_text(header + yaml.safe_dump({k: data[k] for k in ("stop", "joint_names", "states")},
                                            allow_unicode=True, sort_keys=False))
    return path


def verify_in_moveit(node, measured, rows, group="left_arm_with_torso", timeout=5.0):
    """Collision / limit check of each pose by the simulation's MoveIt (/check_state_validity).

    The chassis (virtual_joint) is set to ``measured``; the planning scene is what the
    simulation's left_arm_states loaded (stand, pallet, riser, cartons Isaac publishes).
    Returns [(name, valid, text)], or None when MoveIt does not answer.
    """
    import rclpy
    from geometry_msgs.msg import Transform
    from moveit_msgs.srv import GetStateValidity

    from wheel_robot_stack.arm_remap import GROUP

    client = node.create_client(GetStateValidity, "/check_state_validity")
    if not client.wait_for_service(timeout_sec=timeout):
        return None
    out = []
    for row in rows:
        request = GetStateValidity.Request()
        request.group_name = group
        request.robot_state.is_diff = True  # the right arm etc. stay as MoveIt has them
        request.robot_state.joint_state.name = list(GROUP)
        request.robot_state.joint_state.position = [float(row["joints"][n]) for n in GROUP]
        t = Transform()
        t.translation.x, t.translation.y, t.translation.z = measured[0], measured[1], 0.04
        t.rotation.z, t.rotation.w = math.sin(measured[2] / 2.0), math.cos(measured[2] / 2.0)
        request.robot_state.multi_dof_joint_state.joint_names = ["virtual_joint"]
        request.robot_state.multi_dof_joint_state.transforms = [t]
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        answer = future.result()
        if answer is None:
            out.append((row["name"], False, "no answer"))
            continue
        hits = sorted({f"{c.contact_body_1}<->{c.contact_body_2}" for c in answer.contacts})
        violated = sum(1 for c in answer.constraint_result if not c.result)
        text = "ok" if answer.valid else ("; ".join(hits[:4]) or (f"{violated} constraint(s) violated" if violated else
                                                                   "invalid (joint limits?)"))
        out.append((row["name"], bool(answer.valid), text))
    return out


def _print_verify(results):
    if results is None:
        print("仿真校验: /check_state_validity 无应答 (wheel_robot_moveit 的 move_group 和 left_arm_states 未运行)")
        return True
    bad = [r for r in results if not r[1]]
    for name, valid, text in results:
        print(f"  仿真校验 {name:<8} {'OK' if valid else 'COLLISION/INVALID'}  {'' if valid else text}")
    print(f"仿真校验: {len(results) - len(bad)}/{len(results)} 个姿态无碰撞")
    return not bad


def finish(stop, measured, rows, note, source, out_dir, node=None, verify=False):
    """Print, write the simulation YAML, optionally check in MoveIt. Returns (text, yaml path, all valid)."""
    text = render(stop, measured, rows, note)
    print(text, flush=True)
    path = None
    if out_dir:
        name = f"{stop}_{time.strftime('%Y%m%d_%H%M%S')}.yaml"
        path = write_sim_yaml(Path(out_dir) / name, sim_states(stop, measured, rows, source))
        print(f"仿真状态文件: {path}")
        table = write_cartesian_csv(Path(out_dir) / name.replace(".yaml", "_cartesian.csv"),
                                    cartesian_rows(stop, measured, rows))
        print(f"笛卡尔值 (left_arm_base) + 关节: {table}")
        print(f"  仿真中验证: ros2 run wheel_robot_stack left_arm_states --ros-args -p states_file:={path.resolve()}")
    print(f"  离线复算: ros2 run wheel_robot_stack retarget_stack --stop {stop} "
          f"--measured={measured[0]:.4f},{measured[1]:.4f},{math.degrees(measured[2]):.3f} --verify", flush=True)
    valid = True
    if verify:
        if node is None:
            import rclpy

            rclpy.init()
            helper = rclpy.create_node("retarget_stack_verify")
            valid = _print_verify(verify_in_moveit(helper, measured, rows))
            helper.destroy_node()
            rclpy.try_shutdown()
        else:
            valid = _print_verify(verify_in_moveit(node, measured, rows))
    return text, path, valid


def live(stops, layer, args, ros_args):
    """Navigator arrival -> precise stop measurement -> in-position check -> joints (-> simulation check)."""
    import json

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    node = rclpy.create_node("retarget_stack")
    node.declare_parameter("no_localize", False)
    args.no_localize = args.no_localize or bool(node.get_parameter("no_localize").value)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(String, "/retarget_stack/poses", qos)
    joints_pub = node.create_publisher(String, "/retarget_stack/joints", qos)
    request_pub = node.create_publisher(String, "/apriltag/localize_stop", 10)
    remapper = Remapper()
    bases = ArmBases()
    state = {"pending": None, "done": False}  # pending: {"stop", "estimate", "since"}
    log = node.get_logger()

    def publish(stop, measured, source, check_text):
        rows, note = retarget(stop, stops[stop], measured, layer, remapper, bases)
        if not rows:
            log.warning(note)
            return
        text, path, valid = finish(stop, measured, rows, f"{note}; {source}; {check_text}", source,
                                   args.out_dir, node, args.verify)
        pub.publish(String(data=text))
        joints_pub.publish(String(data=json.dumps({
            "ok": all(r["ok"] for r in rows), "stop": stop, "source": source, "in_position": check_text,
            "measured": [round(measured[0], 4), round(measured[1], 4), round(math.degrees(measured[2]), 3)],
            "sim_yaml": str(path) if path else "", "sim_valid": valid,
            "poses": [{"name": r["name"], "sim_name": SIM_NAMES.get(r["name"], r["name"]), "ok": r["ok"], "why": r["why"],
                       "world_fixed": r["world_fixed"],
                       "cup_in_arm_base": r["in_arm_base"], "carton_in_arm_base": r.get("carton"),
                       "deg": [round(r["joints"]["linear_Link"], 4)]
                       + [round(math.degrees(r["joints"][n]), 2) for n in TORSO[1:] + ARM]} for r in rows],
        }, ensure_ascii=False)))
        if args.once:
            state["done"] = True

    def judge(stop, measured, source):
        ok, check = in_position(stops[stop], measured, args.max_offset_mm / 1000.0, args.max_yaw_deg)
        if not ok:
            log.error(f"'{stop}' 未到位 ({source}): {check}; 超出 {args.max_offset_mm:.0f} mm / {args.max_yaw_deg:.1f} deg，"
                      "不输出关节，请重新导航到位")
            joints_pub.publish(String(data=json.dumps({"ok": False, "stop": stop, "why": f"not in position: {check}"})))
            return
        log.info(f"'{stop}' 到位 ({source}): {check}")
        state["here"] = {"stop": stop, "measured": measured, "source": source, "check": f"到位 {check}"}
        publish(stop, measured, source, f"到位 {check}")

    def on_nav(msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        if event.get("event") == "failed":
            log.error(f"导航失败 {event.get('goal')}: {event.get('reason')}")
            state["pending"] = None
            return
        if event.get("event") != "arrived":
            return
        stop = str(event.get("goal", ""))
        if stop not in stops or not poses_at(stop, layer)[0]:
            log.info(f"到达 '{stop}'：不是有码垛姿态的站点，跳过")
            return
        x, y, yaw = event.get("estimate", stops[stop])
        state["pending"] = {"stop": stop, "estimate": (float(x), float(y), float(yaw)), "since": time.monotonic()}
        if args.no_localize:
            state["pending"] = None
            judge(stop, (float(x), float(y), float(yaw)), "导航估计")
            return
        log.info(f"到达 '{stop}'：请求精定位 /apriltag/localize_stop")
        request_pub.publish(String(data=stop))

    def on_stop_pose(msg):
        answer = json.loads(msg.data)
        stop = str(answer.get("stop", ""))
        pending = state["pending"]
        if pending is not None and pending["stop"] != stop:
            return
        state["pending"] = None
        if not answer.get("ok"):
            log.error(f"'{stop}' 精定位不可用: {answer.get('why')}")
            if pending is not None and args.fallback_estimate:
                judge(stop, pending["estimate"], "导航估计 (精定位失败)")
            return
        if stop not in stops:
            log.warning(f"'{stop}' 不是地图站点")
            return
        x, y, yaw = answer["measured"]
        judge(stop, (float(x), float(y), math.radians(float(yaw))), f"精定位 spread {answer.get('spread_mm')} mm")

    def on_joints(msg):
        state["joints"] = dict(zip(msg.name, msg.position))

    def on_recompute(msg):
        """Re-solve the arm for the waist that /joint_states says has actually been reached."""
        here = state.get("here")
        if here is None:
            log.error("还没有到站结果，腰动完后无法重算")
            return
        joints = state.get("joints") or {}
        missing = [n for n in ("waist_pitch_Link", "waist_yaw_Link") if n not in joints]
        if missing:
            log.error(f"/joint_states 没有 {', '.join(missing)}，确认 w1_joint_bridge 在跑")
            return
        poses, _note = poses_at(here["stop"], layer)
        fixed = [(pose, joints_of(pose)) for pose, world_fixed in poses if world_fixed]
        if not fixed:
            log.warning(f"'{here['stop']}' 没有要按腰部重算的姿态")
            return
        asked = msg.data.strip()
        if asked:
            match = [item for item in fixed if item[0][0] == asked]
            if not match:
                log.error(f"没有姿态 '{asked}'。可选: " + "、".join(p[0] for p, _q in fixed))
                return
            ref_pose, ref_q = match[0]
        else:
            ref_pose, ref_q = min(
                fixed,
                key=lambda item: abs(item[1]["waist_pitch_Link"] - joints["waist_pitch_Link"])
                + abs(item[1]["waist_yaw_Link"] - joints["waist_yaw_Link"]),
            )
        bias_pitch = joints["waist_pitch_Link"] - ref_q["waist_pitch_Link"]
        bias_yaw = joints["waist_yaw_Link"] - ref_q["waist_yaw_Link"]

        def torso_of(pose):
            taught = joints_of(pose)
            return {
                "waist_pitch_Link": taught["waist_pitch_Link"] + bias_pitch,
                "waist_yaw_Link": taught["waist_yaw_Link"] + bias_yaw,
            }

        log.info(
            f"腰部已执行，按反馈重算 '{here['stop']}'（对照 {ref_pose[0]}："
            f"俯仰 {math.degrees(joints['waist_pitch_Link']):+.2f}°，示教 {math.degrees(ref_q['waist_pitch_Link']):+.2f}°，"
            f"偏差 {math.degrees(bias_pitch):+.2f}°；"
            f"偏航 {math.degrees(joints['waist_yaw_Link']):+.2f}°，示教 {math.degrees(ref_q['waist_yaw_Link']):+.2f}°，"
            f"偏差 {math.degrees(bias_yaw):+.2f}°）"
        )
        rows, note = retarget(here["stop"], stops[here["stop"]], here["measured"], layer, remapper, bases, torso_of)
        if not rows:
            log.warning(note)
            return
        text, path, valid = finish(
            here["stop"], here["measured"], rows,
            f"{note}; {here['source']}; {here['check']}; 腰部反馈重算",
            here["source"] + "+waist", args.out_dir, node, args.verify,
        )
        pub.publish(String(data=text))
        joints_pub.publish(String(data=json.dumps({
            "ok": all(r["ok"] for r in rows), "stop": here["stop"], "source": "waist_feedback",
            "waist_bias_deg": [round(math.degrees(bias_pitch), 3), round(math.degrees(bias_yaw), 3)],
            "reference_pose": ref_pose[0],
            "sim_yaml": str(path) if path else "", "sim_valid": valid,
            "poses": [{"name": r["name"], "ok": r["ok"], "why": r["why"],
                       "deg": [round(r["joints"]["linear_Link"], 4)]
                       + [round(math.degrees(r["joints"][n]), 2) for n in TORSO[1:] + ARM]} for r in rows],
        }, ensure_ascii=False)))

    def tick():
        pending = state["pending"]
        if pending is not None and time.monotonic() - pending["since"] > args.localize_timeout:
            state["pending"] = None
            if args.fallback_estimate:
                log.warning(f"'{pending['stop']}' 精定位 {args.localize_timeout:.0f} s 无应答 (apriltag_stop_localize 未运行?)：用导航估计")
                judge(pending["stop"], pending["estimate"], "导航估计 (精定位超时)")
            else:
                log.error(f"'{pending['stop']}' 精定位 {args.localize_timeout:.0f} s 无应答：不输出关节")
        if state["done"]:
            raise SystemExit

    from sensor_msgs.msg import JointState

    node.create_subscription(String, "/apriltag/nav_status", on_nav, 10)
    node.create_subscription(String, "/apriltag/stop_pose", on_stop_pose, 10)
    node.create_subscription(JointState, "/joint_states", on_joints, 10)
    node.create_subscription(String, "/retarget_stack/recompute", on_recompute, 10)
    node.create_timer(0.5, tick)
    log.info("等待导航到站 (/apriltag/nav_status arrived)"
             + ("，直接用导航估计" if args.no_localize else "，到站后请求精定位")
             + f"；到位检查 {args.max_offset_mm:.0f} mm / {args.max_yaw_deg:.1f} deg"
             + "；腰执行完后发 /retarget_stack/recompute 按反馈重算手臂"
             + ("；仿真校验开启" if args.verify else ""))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Re-solve the taught stacking poses for the measured chassis.")
    parser.add_argument("--stop", default="", help="the stop the chassis is at (pickup, park_west_1, ...)")
    parser.add_argument("--measured", default="", help="real base_link x,y,yaw_deg; omit to follow the navigator")
    parser.add_argument("--offset", default="", help="ahead,left,yaw_deg from --stop (stop_pose's offset field)")
    parser.add_argument("--layer", default="", help="place poses per park (tools/plan_layer1_places.py --yaml); "
                        "default: config/layer1_place_poses.yaml when present")
    parser.add_argument("--map", default=None)
    parser.add_argument("--out-dir", default="retarget_out", help="simulation state files go here ('' = none)")
    parser.add_argument("--verify", action="store_true", help="check every pose in the simulation's MoveIt")
    parser.add_argument("--max-offset-mm", type=float, default=30.0, help="in-position check: chassis to the stop")
    parser.add_argument("--max-yaw-deg", type=float, default=2.0, help="in-position check: heading")
    parser.add_argument("--localize-timeout", type=float, default=40.0, help="s to wait for /apriltag/stop_pose")
    parser.add_argument("--no-localize", action="store_true", help="use the navigator's estimate, no stop_localize")
    parser.add_argument("--no-fallback", dest="fallback_estimate", action="store_false",
                        help="no joints when stop_localize fails or does not answer")
    parser.add_argument("--once", action="store_true", help="one stop, then exit")
    parser.add_argument("--all", action="store_true",
                        help="every stop of the layer file (and pickup) at its nominal pose: print and write one CSV")
    args, ros_args = parser.parse_known_args(argv)
    stops = stop_lookup(args.map or default_map())
    layer_path = args.layer or _default_layer()
    layer = load_layer(layer_path) if layer_path else None
    if args.all:
        return write_all(stops, layer, layer_path, args.out_dir)
    if not args.measured and not args.offset:
        return live(stops, layer, args, ros_args)
    stop = args.stop or PICK_STOP
    if stop not in stops:
        parser.error(f"unknown stop '{stop}'")
    reference = stops[stop]
    if args.offset:
        ahead, left, yaw = (float(v) for v in args.offset.split(","))
        measured = from_offset(reference, (ahead, left, math.radians(yaw)))
    else:
        measured = parse_pose(args.measured)
    ok, check = in_position(reference, measured, args.max_offset_mm / 1000.0, args.max_yaw_deg)
    if not ok:
        print(f"未到位: {check} (限 {args.max_offset_mm:.0f} mm / {args.max_yaw_deg:.1f} deg)")
        return 3
    rows, note = retarget(stop, reference, measured, layer)
    if not rows:
        parser.error(note)
    _text, _path, valid = finish(stop, measured, rows, f"{note}; 到位 {check}", "offline", args.out_dir, verify=args.verify)
    return 0 if all(r["ok"] for r in rows) and valid else 2


def write_all(stops, layer, layer_path, out_dir):
    """Cup / carton / joints of every stop in the layer file (and pickup), chassis exactly on the stop."""
    remapper, bases = Remapper(), ArmBases()
    table, ok = [], True
    for stop in [PICK_STOP] + list(layer or {}):
        rows, note = retarget(stop, stops[stop], stops[stop], layer, remapper, bases)
        print(render(stop, stops[stop], rows, note), flush=True)
        table += cartesian_rows(stop, stops[stop], rows)
        ok = ok and all(r["ok"] for r in rows)
    name = (Path(layer_path).stem if layer_path else "builtin") + "_cartesian.csv"
    path = write_cartesian_csv(Path(out_dir or ".") / name, table)
    print(f"笛卡尔值 (left_arm_base) + 关节, {len(table)} 行: {path}")
    return 0 if ok else 2


def _default_layer():
    """config/layer1_place_poses.yaml next to this package (source) or in its share directory."""
    candidates = [Path(__file__).resolve().parent.parent / "config" / "layer1_place_poses.yaml"]
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(Path(get_package_share_directory("wheel_robot_stack")) / "config" / "layer1_place_poses.yaml")
    except Exception:
        pass
    for path in candidates:
        if path.exists():
            return str(path)
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
