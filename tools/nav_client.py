#!/usr/bin/env python3
"""Minimal scheduler-side client for the tile navigator (docs/navigation_interface.md).

As a library:

    nav = NavClient(node)                  # node: your rclpy node, spun in some executor
    nav.wait_ready(10.0)
    goal_id = nav.send("park_west_1")      # returns the id it tagged the goal with
    result = nav.wait(goal_id, 300.0)      # terminal event dict, or None on timeout
    if result is None:
        nav.cancel(goal_id)

From the shell (domain 0: unset ROS_DOMAIN_ID; source tools/ros_env_real.sh first), goals run in order
and the run stops at the first one that does not arrive:

    python3 tools/nav_client.py pickup park_west_1 C2@90
"""

import argparse
import json
import sys
import threading
import time
import uuid

import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String

GOAL_TOPIC = "/apriltag/goto_name"
CANCEL_TOPIC = "/apriltag/nav_cancel"
STATUS_TOPIC = "/apriltag/nav_status"
TERMINAL = ("arrived", "failed", "cancelled", "rejected")


class NavClient:
    """Send goals with ids and collect each goal's terminal event."""

    def __init__(self, node):
        self.node = node
        self.goal_pub = node.create_publisher(String, GOAL_TOPIC, 10)
        self.cancel_pub = node.create_publisher(String, CANCEL_TOPIC, 10)
        self.cond = threading.Condition()
        self.results = {}  # id -> terminal event
        self.progress = {}  # id -> last accepted/started event
        node.create_subscription(String, STATUS_TOPIC, self._on_status, 50)

    def _on_status(self, msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        goal_id = event.get("id") if isinstance(event, dict) else None
        # A duplicate's rejection answers the repeated message, not the goal with that id.
        if goal_id is None or event.get("duplicate"):
            return
        with self.cond:
            if event.get("event") in TERMINAL:
                self.results[goal_id] = event
            else:
                self.progress[goal_id] = event
            self.cond.notify_all()

    def ready(self):
        """The navigator listens for goals and its status reaches us."""
        return self.node.count_subscribers(GOAL_TOPIC) > 0 and self.node.count_publishers(STATUS_TOPIC) > 0

    def wait_ready(self, timeout):
        end = time.monotonic() + timeout
        while not self.ready():
            if time.monotonic() > end:
                return False
            time.sleep(0.1)
        return True

    def send(self, goal, goal_id=None):
        """Queue ``goal`` (stop name, tile, or "x,y[,yaw_deg]"); returns its id."""
        goal_id = goal_id or uuid.uuid4().hex[:12]
        with self.cond:
            self.results.pop(goal_id, None)  # an old result for a reused id is not this goal's
        self.goal_pub.publish(String(data=json.dumps({"goal": goal, "id": goal_id})))
        return goal_id

    def wait(self, goal_id, timeout):
        """The goal's arrived/failed/cancelled/rejected event, or None after ``timeout`` s."""
        with self.cond:
            self.cond.wait_for(lambda: goal_id in self.results, timeout)
            return self.results.pop(goal_id, None)

    def state(self, goal_id):
        """Last non-terminal event seen for the goal (accepted/started), or None."""
        with self.cond:
            return self.progress.get(goal_id)

    def cancel(self, target="all"):
        """Cancel by id, goal text or name; "all" cancels the running goal and the queue."""
        self.cancel_pub.publish(String(data=target))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("goals", nargs="+", help="goals in order: pickup, park_west_1, C2@90, 0.5,-1.2,90 ...")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per goal before cancelling it")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("nav_client")
    nav = NavClient(node)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    code = 0
    try:
        if not nav.wait_ready(10.0):
            print("no navigator: start it with tools/real_run.sh", file=sys.stderr)
            return 1
        for goal in args.goals:
            goal_id = nav.send(goal)
            print(f"-> {goal} (id {goal_id})", flush=True)
            result = nav.wait(goal_id, args.timeout)
            if result is None:
                nav.cancel(goal_id)
                result = nav.wait(goal_id, 5.0) or {"event": "timeout"}
            print(f"<- {goal}: {result['event']}" + (f" ({result['reason']})" if result.get("reason") else ""), flush=True)
            if result["event"] != "arrived":
                code = 2
                break
    except KeyboardInterrupt:
        nav.cancel("all")
        time.sleep(0.3)  # let the cancel go out before the node goes away
        code = 130
    finally:
        # Stop the spin thread before tearing down, or rclcpp aborts at exit.
        executor.shutdown()
        spinner.join(2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
