#!/usr/bin/env python3
"""Step the first-layer cycle in Isaac Sim through wheel_robot_moveit's left_arm_states.

For each slot of the cycle file (tools/make_sim_cycle.py): ask Isaac for that
slot's carton on the stand (``stack_spawn``, as first_row does; box_0 is there
from the start), then send every state to ``/left_arm_states/goto`` and wait for
``/left_arm_states/current``. left_arm_states drives the chassis to the state's
stop with tile_nav when it is elsewhere, plans in MoveIt and moves the arm in
Isaac. After each state this prints the commanded joints, the joints Isaac
reached (``/joint_states``) and the chassis pose (``/apriltag/odom``), and
appends them to a CSV.

Modes: ``--pause stop`` (default) waits for Enter before each stop's states,
``--pause state`` before every state, ``--pause none`` runs through.
Typing ``s`` at a pause skips that stop, ``q`` quits.

Run it in a terminal with the simulation's ROS settings (tools/sim_cycle.sh does that).
"""

import argparse
import csv
import json
import math
import sys
import threading
import time
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cycle", nargs="?", default="retarget_out/sim_cycle_layer1.yaml")
    parser.add_argument("--slots", default="", help="only these slots (1-based, comma-separated)")
    parser.add_argument("--pause", choices=("stop", "state", "none"), default="stop")
    parser.add_argument("--timeout", type=float, default=300.0, help="s per state (driving included)")
    parser.add_argument("--no-spawn", action="store_true", help="do not ask Isaac for cartons")
    parser.add_argument("--csv", default="", help="log file (default: next to the cycle file)")
    args = parser.parse_args()

    import rclpy
    import rclpy.executors
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Int32, String

    data = yaml.safe_load(Path(args.cycle).read_text())
    names = data["joint_names"]
    by_name = {s["name"]: s for s in data["states"]}
    cycle = data["cycle"]
    if args.slots:
        wanted = {int(s) for s in args.slots.split(",")}
        cycle = [c for c in cycle if c["slot"] in wanted]

    rclpy.init()
    node = rclpy.create_node("sim_cycle")
    goto = node.create_publisher(String, "/left_arm_states/goto", 10)
    spawn = node.create_publisher(Int32, "stack_spawn", 10)
    seen = {"current": None, "stamp": 0.0, "joints": {}, "odom": None, "ready": None}

    def on_current(msg):
        seen["current"], seen["stamp"] = msg.data, time.monotonic()

    def on_joints(msg):
        seen["joints"].update(zip(msg.name, msg.position))

    def on_odom(msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        seen["odom"] = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def on_ready(msg):
        seen["ready"] = int(msg.data)

    node.create_subscription(String, "/left_arm_states/current", on_current, 10)
    node.create_subscription(JointState, "/joint_states", on_joints, 20)
    node.create_subscription(Odometry, "/apriltag/odom", on_odom, 10)
    node.create_subscription(Int32, "stack_box_ready", on_ready, 10)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()

    time.sleep(1.5)
    if node.count_subscribers("/left_arm_states/goto") == 0:
        print("left_arm_states is not running: start it with the cycle file, e.g.\n"
              f"  tools/left_arm_states.sh -p states_file:={Path(args.cycle).resolve()}")
        return 1

    log_path = Path(args.csv) if args.csv else Path(args.cycle).with_name(Path(args.cycle).stem + "_run.csv")
    log = log_path.open("w", newline="")
    writer = csv.writer(log)
    writer.writerow(["slot", "state", "reached", "seconds", "chassis_x", "chassis_y", "chassis_yaw_deg", "max_err_deg"]
                    + [f"cmd_{n}" for n in names] + [f"got_{n}" for n in names])

    def deg_row(values):
        return [f"{values[0] * 1000:.1f}mm"] + [f"{math.degrees(v):.1f}" for v in values[1:]]

    def pause(text):
        try:
            answer = input(f"{text} [Enter = go, s = skip, q = quit] ").strip().lower()
        except EOFError:
            answer = ""
        return answer

    results = []
    try:
        for c in cycle:
            print(f"\n=== slot {c['slot']}: carton box_{c['carton']}, pickup -> {c['park']} ===")
            if args.pause == "stop":
                a = pause(f"slot {c['slot']}:")
                if a == "q":
                    break
                if a == "s":
                    continue
            if not args.no_spawn and c["carton"] > 0:
                seen["ready"] = None
                for _ in range(3):
                    spawn.publish(Int32(data=int(c["carton"])))
                    time.sleep(0.1)
                end = time.monotonic() + 15.0
                while time.monotonic() < end and seen["ready"] != c["carton"]:
                    time.sleep(0.1)
                print(f"  carton box_{c['carton']} " + ("on the stand" if seen["ready"] == c["carton"]
                                                        else "not confirmed (stack_box_ready); going on"))
                time.sleep(1.0)
            for name in c["states"]:
                state = by_name[name]
                if args.pause == "state":
                    a = pause(f"  {name} ({state['description']}):")
                    if a == "q":
                        raise KeyboardInterrupt
                    if a == "s":
                        continue
                target = [float(v) for v in state["joints"]]
                print(f"  -> {name:<22} at {state['base']:<12} cmd " + " ".join(deg_row(target)))
                seen["current"] = None
                start = time.monotonic()
                goto.publish(String(data=name))
                while time.monotonic() - start < args.timeout and seen["current"] != name:
                    time.sleep(0.1)
                reached = seen["current"] == name
                seconds = time.monotonic() - start
                time.sleep(0.5)
                got = [float(seen["joints"].get(n, float("nan"))) for n in names]
                err = max(abs(math.degrees(g - t)) if i else abs(g - t) * 1000 for i, (g, t) in enumerate(zip(got, target)))
                odom = seen["odom"] or (float("nan"),) * 3
                print(f"     {'reached' if reached else 'NOT REACHED':<11} {seconds:5.1f} s   got " + " ".join(deg_row(got))
                      + f"   max err {err:.2f}   chassis ({odom[0]:.3f}, {odom[1]:.3f}, {math.degrees(odom[2]):.1f} deg)")
                writer.writerow([c["slot"], name, reached, round(seconds, 1), round(odom[0], 4), round(odom[1], 4),
                                 round(math.degrees(odom[2]), 2), round(err, 3)]
                                + [round(v, 5) for v in target] + [round(v, 5) for v in got])
                log.flush()
                results.append((c["slot"], name, reached))
                if not reached:
                    print("     left_arm_states did not report it (see its terminal for why); stopping this slot")
                    break
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        executor.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    ok = sum(1 for r in results if r[2])
    print(f"\n{ok}/{len(results)} states reached; log {log_path}")
    print(json.dumps({"failed": [f"{s}:{n}" for s, n, r in results if not r]}))
    return 0 if ok == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())
