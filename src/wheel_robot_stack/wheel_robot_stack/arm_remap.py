"""Re-solve preset arm waypoints for where the chassis really stopped.

Arm waypoints (lift, waist pitch, waist yaw, J1..J7) are taught or planned
with the chassis at a reference pose: the tile-map stop of the state's
``base``, or the pose measured when they were taught. The navigator stops a
few centimetres / degrees off, measured by apriltag_stop_localize. For every
waypoint this keeps the suction cup at the same pose in the world (so on the
same carton, over the same slot) and solves the seven arm joints again for
the measured chassis pose: local IK from the preset joints (chain.Chain), the
torso joints unchanged, the spare degree of freedom pulled toward the preset
posture. Only joint positions come out.

    # once, from the numbers apriltag_stop_localize printed
    ros2 run wheel_robot_stack arm_remap --states left_arm_states.yaml --stop pickup --measured 0.061,-1.588,1.3
    ros2 run wheel_robot_stack arm_remap --states left_arm_states.yaml --stop pickup --offset 0.007,0.012,1.3
    # or keep listening to /apriltag/stop_pose, publish /arm_remap/joints (JSON)
    ros2 run wheel_robot_stack arm_remap --states left_arm_states.yaml --listen

``--measured x,y,yaw_deg`` is base_link in the world, ``--offset ahead,left,yaw_deg``
the same relative to the stop (the ``offset`` field of /apriltag/stop_pose).
A state may carry ``base_measured: [x, y, yaw_deg]``: the chassis pose
measured when it was taught, used as its reference instead of the stop.

Output (stdout, ``--out`` file, or the topic): per state the joints in rad
(``joints``), and ``deg`` as [lift mm, waist pitch, waist yaw, J1..J7 deg]
for the W1 controller. A state that cannot be re-solved within the vendor
limits (J6/J7 rule included) is reported with ``ok: false`` and its preset
joints are not replaced.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import yaml

from wheel_robot_nav.arm_limits import JOINT_LIMITS, arm_errors
from wheel_robot_stack.chain import Chain, chassis_transform

TORSO = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]
ARM = [f"Link{i}_L_joint" for i in range(1, 8)]
GROUP = TORSO + ARM
MAX_CHANGE = math.radians(25.0)  # one joint: more than this for a few cm means another IK branch


def _share(package, *parts):
    try:
        from ament_index_python.packages import get_package_share_directory

        return os.path.join(get_package_share_directory(package), *parts)
    except Exception:
        return ""


def default_urdf():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "wheel_robot_arm.urdf")
    # real workspace: wheel_robot_stack/config/wheel_robot_arm.urdf; simulation: the MoveIt URDF it is copied from
    for path in (_share("wheel_robot_stack", "config", "wheel_robot_arm.urdf"), here,
                 _share("wheel_robot_moveit_config", "config", "wheel_robot.urdf")):
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError("wheel_robot_arm.urdf (wheel_robot_stack/config) or wheel_robot_moveit_config/config/wheel_robot.urdf")


def default_map():
    for path in (os.path.join(os.getcwd(), "wheel_robot_floor_tags_1x1.json"),
                 _share("wheel_robot_apriltag", "config", "wheel_robot_floor_tags_1x1.json")):
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError("wheel_robot_floor_tags_1x1.json (run from the workspace root)")


def parse_pose(text):
    x, y, yaw = (float(v) for v in str(text).split(","))
    return (x, y, math.radians(yaw))


def stop_lookup(map_path):
    with open(map_path, encoding="utf-8") as handle:
        cell = json.load(handle)["cell"]
    return {s["name"]: (float(s["x"]), float(s["y"]), float(s["yaw"])) for s in cell["stops"]}


def resolve_base(base, stops):
    """(x, y, yaw) of a state's ``base``: a stop name or ``x,y,yaw_deg``."""
    if base in stops:
        return stops[base]
    return parse_pose(base)


def from_offset(stop, offset):
    """World pose from an (ahead, left, yaw) offset in the stop's frame."""
    c, s = math.cos(stop[2]), math.sin(stop[2])
    return (stop[0] + c * offset[0] - s * offset[1], stop[1] + s * offset[0] + c * offset[1], stop[2] + offset[2])


class Remapper:
    def __init__(self, urdf_path=None):
        with open(urdf_path or default_urdf(), encoding="utf-8") as handle:
            self.chain = Chain(handle.read(), "base_link", "suction_tcp_L")
        # vendor limits 1 deg inside for the solver; arm_errors checks the real ones after
        self.limits = {n: (JOINT_LIMITS[int(n[4])][0] + math.radians(1.0), JOINT_LIMITS[int(n[4])][1] - math.radians(1.0))
                       for n in ARM}

    def remap(self, joints, reference, measured, torso=None):
        """New joints (dict) keeping the cup's world pose when base_link moves reference -> measured.

        ``torso`` locks linear_Link / waist pitch / waist yaw (radians) to the values the
        body actually reached. The cup target stays the taught joints at ``reference``.
        Returns (values, problem): problem is "" when it is fine.
        """
        preset = {n: float(joints[n]) for n in GROUP}
        cup = self.chain.fk(preset, chassis_transform(*reference))
        seed = dict(preset)
        if torso:
            seed.update({n: float(torso[n]) for n in TORSO if n in torso})
        now = chassis_transform(*measured)
        values = self.chain.solve(cup, seed, now, ARM, prefer=seed, limits=self.limits, iterations=200, pull=0.05)
        if values is None:
            return seed, "no IK solution near the preset posture"
        check = self.chain.fk(values, now)
        position = float(np.linalg.norm(check[:3, 3] - cup[:3, 3]))
        if position > 5e-4:
            return preset, f"cup off by {position * 1000:.1f} mm"
        turn = math.acos(max(-1.0, min(1.0, (float(np.trace(check[:3, :3].T @ cup[:3, :3])) - 1.0) / 2.0)))
        if turn > math.radians(0.2):
            return preset, f"cup turned by {math.degrees(turn):.2f} deg"
        problems = arm_errors({n: values[n] for n in ARM})
        if problems:
            return preset, problems[0]
        change = max(abs(values[n] - preset[n]) for n in ARM)
        if change > MAX_CHANGE:
            return preset, f"a joint would move {math.degrees(change):.0f} deg (another IK branch)"
        return values, ""


def resolve_states(path):
    """``path`` as given, else a file of that name in wheel_robot_stack/config (source or install)."""
    if os.path.exists(path):
        return path
    name = os.path.basename(path)
    for candidate in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", name),
                      _share("wheel_robot_stack", "config", name)):
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"{path} (also looked in wheel_robot_stack/config)")


def load_states(path):
    """(joint_names, [state dicts with name, joints, base, base_measured])."""
    path = resolve_states(path)
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    names = list(data.get("joint_names", GROUP))
    if names != GROUP:
        raise ValueError(f"{path}: joint_names must be {GROUP}")
    return data["states"]


def remap_states(remapper, states, stops, measured, stop=None, reference=None, only=None):
    out = []
    for state in states:
        name = state["name"]
        if only and name not in only:
            continue
        base = state.get("base")
        if stop is not None and base is not None and base != stop and resolve_base(base, stops) != stops.get(stop):
            continue
        if base is None and reference is None:
            continue  # no chassis pose to correct against (stowed etc.)
        if reference is not None:
            ref = reference
        elif state.get("base_measured"):
            x, y, yaw = state["base_measured"]
            ref = (float(x), float(y), math.radians(float(yaw)))
        else:
            ref = resolve_base(base, stops)
        joints = dict(zip(GROUP, state["joints"]))
        values, problem = remapper.remap(joints, ref, measured)
        row = [values[n] for n in GROUP]
        out.append({
            "name": name, "ok": not problem, "why": problem,
            "joints": [round(v, 5) for v in row],
            "deg": [round(row[0] * 1000.0, 1)] + [round(math.degrees(v), 2) for v in row[1:]],
            "change_deg": [round(math.degrees(values[n] - joints[n]), 2) for n in ARM],
        })
    return out


def _print(result):
    print(f"measured {result['measured']}  reference {result.get('reference') or 'per state'}")
    for row in result["states"]:
        flag = "" if row["ok"] else f"   NOT REMAPPED: {row['why']}"
        print(f"  {row['name']:<20} lift {row['deg'][0]:6.1f} mm  waist {row['deg'][1]:6.2f} {row['deg'][2]:6.2f}  "
              f"J1..J7 " + " ".join(f"{v:7.2f}" for v in row["deg"][3:]) + flag)


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # show each remap at once, also when logged to a file
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--states", required=True, help="left_arm_states-style YAML")
    parser.add_argument("--stop", help="only states whose base is this stop; also the stop for --offset")
    parser.add_argument("--measured", help="x,y,yaw_deg of base_link in the world")
    parser.add_argument("--offset", help="ahead,left,yaw_deg relative to --stop")
    parser.add_argument("--reference", help="x,y,yaw_deg the waypoints were made for (default: each state's base)")
    parser.add_argument("--only", help="comma-separated state names")
    parser.add_argument("--map", default=None)
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--out", help="write the JSON here")
    parser.add_argument("--listen", action="store_true", help="remap on every /apriltag/stop_pose, publish /arm_remap/joints")
    args, ros_args = parser.parse_known_args(argv)
    stops = stop_lookup(args.map or default_map())
    states = load_states(args.states)
    remapper = Remapper(args.urdf)
    only = set(args.only.split(",")) if args.only else None
    reference = parse_pose(args.reference) if args.reference else None

    if args.listen:
        return _listen(remapper, states, stops, reference, only, ros_args)

    if args.measured:
        measured = parse_pose(args.measured)
    elif args.offset and args.stop:
        ahead, left, yaw = (float(v) for v in args.offset.split(","))
        measured = from_offset(stops[args.stop], (ahead, left, math.radians(yaw)))
    else:
        parser.error("give --measured, or --stop with --offset")
    rows = remap_states(remapper, states, stops, measured, args.stop, reference, only)
    result = {"stop": args.stop, "measured": [round(measured[0], 4), round(measured[1], 4), round(math.degrees(measured[2]), 3)],
              "reference": args.reference, "states": rows}
    _print(result)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
    return 0 if all(r["ok"] for r in rows) else 2


def _listen(remapper, states, stops, reference, only, ros_args):
    import rclpy
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    node = rclpy.create_node("arm_remap")
    pub = node.create_publisher(String, "/arm_remap/joints", 10)

    def on_pose(msg):
        answer = json.loads(msg.data)
        if not answer.get("ok"):
            node.get_logger().warn(f"stop_pose not usable: {answer.get('why')}")
            return
        x, y, yaw = answer["measured"]
        measured = (x, y, math.radians(yaw))
        stop = answer.get("stop") if answer.get("stop") in stops else None
        rows = remap_states(remapper, states, stops, measured, stop, reference, only)
        result = {"stop": answer.get("stop"), "measured": answer["measured"], "reference": None, "states": rows}
        pub.publish(String(data=json.dumps(result)))
        _print(result)

    node.create_subscription(String, "/apriltag/stop_pose", on_pose, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
