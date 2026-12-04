"""Drive the chassis to named positions on the tile floor, on the tag + odometry pose.

Goals
* parameter ``goals``: ``;``-separated, run in order at start, e.g.
  ``"park_west_1;C5@90;pickup"``.
* topic ``apriltag/goto_name`` (``std_msgs/String``): same text, one goal.
* topic ``apriltag/goto`` (``geometry_msgs/PoseStamped`` in ``world``).

A goal is a tile (``C2``: tile centre, heading kept; ``C2@90``: and heading
90 deg), a stacker stop (``pickup``, ``park_west_1`` ... see the map's
``cell.stops``), or ``x,y[,yaw_deg]`` in world metres.

Each goal: plan an axis-aligned route (``tile_map``), translate holding one
heading, stop at the start of the last leg until a fresh tag fix arrives (or
``checkpoint_wait`` runs out), drive the last leg, then yaw in place.
The drive loop itself is ``navigate.AprilTagNavigate._drive``.

Publishes ``apriltag/path``, ``apriltag/goal``, ``apriltag/arrived`` and a JSON
``apriltag/nav_status`` line per goal (and ``{"event": "done"}`` at the end
of the ``goals`` list).
"""

import collections
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path
from rclpy.parameter import Parameter
from std_msgs.msg import String

from wheel_robot_apriltag.motion import wrap
from wheel_robot_apriltag.navigate import AprilTagNavigate
from wheel_robot_apriltag.tile_map import Goal, NoRoute, TileMap, footprint_gap


class TileNavigate(AprilTagNavigate):
    def __init__(self):
        super().__init__()
        self.declare_parameter("map_path", "")
        self.declare_parameter("goals", "")
        self.declare_parameter("serve", True)  # keep taking topic goals after the list
        self.declare_parameter("checkpoint_wait", 3.0)
        self.declare_parameter("fix_max_age", 0.6)
        self.declare_parameter("leg_pos_tol", 0.05)
        self.declare_parameter("final_pos_tol", 0.02)
        self.declare_parameter("final_yaw_tol", 0.03)
        self.declare_parameter("margin", 0.08)
        path = str(self.get_parameter("map_path").value) or None
        self.map = TileMap(path)
        self.queue = collections.deque()
        self.last_fix = None  # monotonic time of the last accepted tag fix
        self.guard = 0.05
        self.status_pub = self.create_publisher(String, "apriltag/nav_status", 10)
        self.create_subscription(PoseWithCovarianceStamped, "apriltag/tag_fix", self._on_fix, 10)
        self.create_subscription(String, "apriltag/goto_name", self._on_goal_name, 10)
        self.create_subscription(PoseStamped, "apriltag/goto", self._on_goal_pose, 10)

    # -- inputs --------------------------------------------------------------

    def _on_fix(self, _msg):
        self.last_fix = time.monotonic()

    def _on_goal_name(self, msg):
        try:
            self.queue.append(self.map.parse_goal(msg.data))
        except ValueError as error:
            self.get_logger().error(str(error))

    def _on_goal_pose(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.position
        self.queue.append(Goal(f"pose ({p.x:.2f}, {p.y:.2f})", p.x, p.y, yaw))

    # -- main ----------------------------------------------------------------

    def run(self):
        for text in str(self.get_parameter("goals").value).split(";"):
            if text.strip():
                try:
                    self.queue.append(self.map.parse_goal(text))
                except ValueError as error:
                    self.get_logger().error(str(error))
                    return
        listed = len(self.queue)
        if not self._wait_pose(30.0):
            self.get_logger().error(
                "No /apriltag/odom within 30 s: is Isaac Sim playing, and are wheel_odometry and "
                "apriltag_tile_localize running? The localizer starts publishing after its first tag fix."
            )
            return
        x, y, yaw = self.pose
        self.get_logger().info(
            f"Localized at ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg, tile {self.map.tile_name(x, y)}. "
            f"{listed} goal(s) queued."
        )
        done_listed = 0
        while rclpy.ok():
            if self.queue:
                goal = self.queue.popleft()
                self.go_to(goal)
                done_listed += 1
                if done_listed == listed:
                    self._report({"event": "done"})
                continue
            if not bool(self.get_parameter("serve").value):
                break
            rclpy.spin_once(self, timeout_sec=0.1)

    def go_to(self, goal):
        start = self.pose
        self.goal_pub.publish(self._stamp((goal.x, goal.y, goal.yaw if goal.yaw is not None else start[2])))
        try:
            plan = self.map.plan(start, goal, margin=float(self.get_parameter("margin").value))
        except NoRoute as error:
            self.get_logger().error(str(error))
            self._report({"event": "failed", "goal": goal.name, "reason": str(error)})
            return False
        self._publish_plan(start, plan)
        text = " | ".join(
            f"heading {math.degrees(yaw):.0f} deg: " + " -> ".join(f"({px:.2f}, {py:.2f})" for px, py in points)
            for yaw, points in plan.segments
        )
        self.get_logger().info(f"Goal {goal.name}: {text}, then yaw to {math.degrees(plan.goal_yaw):.0f} deg")
        # Inward motion is only refused closer than the goal itself sits to the cartons.
        goal_gap = footprint_gap((goal.x, goal.y, plan.goal_yaw), self.map.half, self.map.obstacles["cartons"])
        self.guard = max(0.0, min(0.05, goal_gap - 0.02))
        ok = True
        last_segment = len(plan.segments) - 1
        for index, (yaw, points) in enumerate(plan.segments):
            if ok and abs(wrap(yaw - self.pose[2])) > float(self.get_parameter("final_yaw_tol").value):
                ok = self._leg(self.pose[0], self.pose[1], yaw, turning=True, final=False)
            for k, (px, py) in enumerate(points):
                if not ok:
                    break
                final = index == last_segment and k == len(points) - 1
                if final:
                    self._checkpoint()
                ok = self._leg(px, py, yaw, turning=False, final=final)
        if ok:
            gx, gy = plan.segments[-1][1][-1]
            ok = self._leg(gx, gy, plan.goal_yaw, turning=True, final=True)
        self._stop_wheels()
        if not ok:
            self._report({"event": "failed", "goal": goal.name, "reason": "drive loop gave up"})
            return False
        x, y, yaw = self.pose
        self.arrived_pub.publish(self._stamp(self.pose))
        error_cm = math.hypot(goal.x - x, goal.y - y) * 100.0
        self.get_logger().info(
            f"Arrived at {goal.name}: estimate ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg, "
            f"{error_cm:.1f} cm from the goal by the estimate"
        )
        self._report(
            {
                "event": "arrived",
                "goal": goal.name,
                "goal_pose": [goal.x, goal.y, plan.goal_yaw],
                "estimate": [x, y, yaw],
            }
        )
        self.sleep(float(self.get_parameter("dwell").value))
        return True

    def _leg(self, x, y, yaw, turning, final):
        tol = float(self.get_parameter("final_pos_tol" if final else "leg_pos_tol").value)
        params = [Parameter("pos_tol", Parameter.Type.DOUBLE, tol)]
        if final:
            params.append(Parameter("yaw_tol", Parameter.Type.DOUBLE, float(self.get_parameter("final_yaw_tol").value)))
        self.set_parameters(params)
        # _drive's time budget is wall time sized for real-time motion. When the
        # simulator runs slower than real time (or the last centimetres are slow)
        # it gives up while the chassis is still closing in. Continue while each
        # attempt makes progress; stop when one does not.
        remaining = self._remaining(x, y, yaw, turning)
        for attempt in range(5):
            if self._drive(x, y, yaw, yaw, turning=turning):
                return True
            now = self._remaining(x, y, yaw, turning)
            if now > remaining - 0.005:
                self.get_logger().error(f"No progress toward ({x:.3f}, {y:.3f}); giving up this leg")
                return False
            self.get_logger().info(f"Leg budget ran out still closing in ({now * 100:.1f} cm/rad-equivalent left); continuing")
            remaining = now
        return False

    def _remaining(self, x, y, yaw, turning):
        """Distance left, plus the heading error (0.3 m per rad) when the leg turns."""
        if self.pose is None:
            return float("inf")
        left = math.hypot(x - self.pose[0], y - self.pose[1])
        if turning:
            left += 0.3 * abs(wrap(yaw - self.pose[2]))
        return left

    def _checkpoint(self):
        """Hold still until a tag fix newer than the stop arrives, or ``checkpoint_wait`` passes."""
        max_age = float(self.get_parameter("fix_max_age").value)
        if self.last_fix is not None and time.monotonic() - self.last_fix <= max_age:
            return
        self._stop_wheels()
        stopped = time.monotonic()
        deadline = stopped + float(self.get_parameter("checkpoint_wait").value)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.last_fix is not None and self.last_fix >= stopped:
                self.get_logger().info(f"Checkpoint: fresh tag fix after {time.monotonic() - stopped:.1f} s")
                return
        self.get_logger().warn(
            "Checkpoint: no tag in view; the last leg runs on odometry since the previous fix"
        )

    def _report(self, data):
        self.status_pub.publish(String(data=json.dumps(data)))

    def _publish_plan(self, start, plan):
        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses.append(self._stamp(start))
        for yaw, points in plan.segments:
            for px, py in points:
                path.poses.append(self._stamp((px, py, yaw)))
        gx, gy = plan.segments[-1][1][-1]
        path.poses.append(self._stamp((gx, gy, plan.goal_yaw)))
        self.path_pub.publish(path)

    def _keep_off_pallet(self, forward, lateral, turn):
        """Drop any command that closes the gap to the cartons once inside the goal's own gap."""
        if self.pose is None:
            return forward, lateral, turn
        x, y, yaw = self.pose
        rect = self.map.obstacles["cartons"]
        gap = footprint_gap(self.pose, self.map.half, rect)
        if gap >= self.guard:
            return forward, lateral, turn
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_x = cosine * forward - sine * lateral
        world_y = sine * forward + cosine * lateral
        inward_x = (rect[0] + rect[2]) / 2.0 - x
        inward_y = (rect[1] + rect[3]) / 2.0 - y
        norm = math.hypot(inward_x, inward_y) or 1.0
        closing = (world_x * inward_x + world_y * inward_y) / norm
        if closing > 0.0:
            world_x -= closing * inward_x / norm
            world_y -= closing * inward_y / norm
            forward = cosine * world_x + sine * world_y
            lateral = -sine * world_x + cosine * world_y
            turn = 0.0
        return forward, lateral, turn


def main():
    rclpy.init()
    node = TileNavigate()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_wheels()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
