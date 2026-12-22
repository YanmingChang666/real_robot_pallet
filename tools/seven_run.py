#!/usr/bin/env python3
"""Drive the 3-layer, 7-per-layer stack: pickup -> park, carton by carton (tools/plan_seven.py's plan).

For every carton, in the plan's order (layer 1 cartons 1..7, then layer 2, ...):

  1. start ``retarget_stack --once --layer seven_layer<N>_place_poses.yaml`` (unless
     --no-retarget), so the joints of this stop come from this carton's layer;
  2. send the goal on /apriltag/goto_name and wait for /apriltag/nav_status
     ``arrived`` (``failed`` stops the run);
  3. wait for retarget_stack to localize and publish (/retarget_stack/joints);
  4. wait until the arm has picked / placed: Enter in this terminal, or any
     message on --done-topic from your arm program.

Done once for ``pickup`` and once for the carton's park. A run stops on the
first failure and prints the --start to resume from.

    tools/seven_run.sh --dry-run                    # list the 42 goals, send nothing
    tools/seven_run.sh                              # all 3 layers, Enter after each pick / place
    tools/seven_run.sh --start 2-1                  # from layer 2, carton 1
    tools/seven_run.sh --layers 1 --done-topic /arm_done
    tools/seven_run.sh --plan src/wheel_robot_stack/config/seven_v2_place_poses.yaml   # the v2 layout
    tools/seven_run.sh --plan src/wheel_robot_stack/config/seven_v3_place_poses.yaml --layers 1-8   # v3: 5 per layer, west + far stops, 8 layers

Run no other retarget_stack at the same time (it would answer the same arrival
with the wrong layer's joints).
"""

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "src" / "wheel_robot_stack" / "config"


def plan(path, layers, start):
    boxes = yaml.safe_load(Path(path).read_text())["boxes"]
    out = [b for b in boxes if b["layer"] in layers]
    if start:
        layer, order = (int(v) for v in start.split("-"))
        out = [b for b in out if (b["layer"], b["order"]) >= (layer, order)]
    return out


def parse_layers(text):
    """"1,2,3" or "1-9" or "1-3,7" -> {layer numbers}."""
    out = set()
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return out


def layer_file(plan_path, layer):
    """seven_place_poses.yaml -> seven_layer<N>_place_poses.yaml (seven_v2_... -> seven_v2_layer<N>_...)."""
    p = Path(plan_path)
    return p.with_name(p.name.replace("_place_poses", f"_layer{layer}_place_poses"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", default=str(CONFIG / "seven_place_poses.yaml"))
    parser.add_argument("--layers", default="1,2,3", help='layers to run: "1,2,3", "1-9", "4-6"')
    parser.add_argument("--start", default="", help="layer-carton to start at, e.g. 2-4")
    parser.add_argument("--dry-run", action="store_true", help="print the goals only")
    parser.add_argument("--no-retarget", dest="retarget", action="store_false",
                        help="do not start retarget_stack per stop (you run your own)")
    parser.add_argument("--done-topic", default="", help="std_msgs/String topic your arm program publishes when done")
    parser.add_argument("--nav-timeout", type=float, default=300.0)
    parser.add_argument("--retarget-timeout", type=float, default=90.0)
    args = parser.parse_args()
    args.plan = str(Path(args.plan).resolve())
    again = "tools/seven_run.sh" + ("" if Path(args.plan) == CONFIG / "seven_place_poses.yaml" else f" --plan {args.plan}")
    boxes = plan(args.plan, parse_layers(args.layers), args.start)
    steps = []
    for b in boxes:
        tag = f"L{b['layer']}-{b['order']} {b['name']}"
        steps.append((b, "pickup", f"{tag}: pick"))
        steps.append((b, b["park"], f"{tag}: place at {b['park']}"))
    for k, (b, goal, text) in enumerate(steps, 1):
        print(f"{k:3d}  goto {goal:<13} {text}")
    if args.dry_run or not steps:
        return 0

    import rclpy
    import rclpy.executors
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("seven_run")
    goal_pub = node.create_publisher(String, "/apriltag/goto_name", 10)
    events = queue.Queue()
    node.create_subscription(String, "/apriltag/nav_status", lambda m: events.put(("nav", m.data)), 10)
    node.create_subscription(String, "/retarget_stack/joints", lambda m: events.put(("joints", m.data)), 10)
    if args.done_topic:
        node.create_subscription(String, args.done_topic, lambda m: events.put(("done", m.data)), 10)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    time.sleep(1.0)
    if node.count_subscribers("/apriltag/goto_name") == 0:
        print("没有节点订阅 /apriltag/goto_name：先启动 tools/tile_nav_real.sh navigate:=true", file=sys.stderr)
        executor.shutdown()
        spinner.join(timeout=2.0)
        rclpy.try_shutdown()
        return 1

    def wait_for(kind, test, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                got, data = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if got == kind:
                result = test(data)
                if result is not None:
                    return result
        return None

    def nav_result(data):
        try:
            event = json.loads(data)
        except ValueError:
            return None
        if event.get("event") in ("arrived", "failed", "cancelled", "rejected") and event.get("goal") == goal:
            return event
        return None

    try:
        for k, (b, goal, text) in enumerate(steps, 1):
            print(f"\n[{k}/{len(steps)}] {text}", flush=True)
            proc = None
            if args.retarget:
                proc = subprocess.Popen(["ros2", "run", "wheel_robot_stack", "retarget_stack", "--once",
                                         "--layer", str(layer_file(args.plan, b["layer"])), "--out-dir", str(ROOT / "retarget_out")],
                                        cwd=str(ROOT))
                time.sleep(3.0)  # let it subscribe to nav_status before the goal goes out
            while not events.empty():
                events.get_nowait()
            goal_pub.publish(String(data=goal))
            event = wait_for("nav", nav_result, args.nav_timeout)
            if event is None or event.get("event") != "arrived":
                why = "no answer" if event is None else event.get("reason", "failed")
                print(f"导航到 {goal} 失败: {why}；继续: {again} --start {b['layer']}-{b['order']}")
                return 2
            print(f"  到达 {goal}", flush=True)
            if proc is not None:
                try:
                    code = proc.wait(timeout=args.retarget_timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    code = "timeout"
                if code != 0:
                    print(f"  retarget_stack 结束码 {code}：检查它的输出（未到位 / 定位失败 / 无解）后再继续")
            if args.done_topic:
                print(f"  等待机械臂完成 ({args.done_topic}) ...", flush=True)
                if wait_for("done", lambda d: d, 1e9) is None:
                    return 3
            else:
                answer = input("  机械臂完成后按 Enter 继续 (q 退出): ")
                if answer.strip().lower() == "q":
                    print(f"继续: {again} --start {b['layer']}-{b['order']}")
                    return 0
        print("\n3 层完成" if len(boxes) == 21 else "\n完成")
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        executor.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
