"""Judge arrival from the simulator ground truth, without a viewport.

The navigator closes the loop on ``/apriltag/odom``. This node does not
command the wheels. When the navigator publishes ``/apriltag/arrived``, the
chassis pose on ``/ground_truth_odom`` must sit inside the tolerance. A tag
estimate that says "here" while the body is still short is a failure.
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


def _yaw(quat):
    return math.atan2(2.0 * quat.w * quat.z, 1.0 - 2.0 * quat.z * quat.z)


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class AprilTagSupervise(Node):
    def __init__(self):
        super().__init__("apriltag_supervise")
        self.declare_parameter("pos_tol", 0.05)
        self.declare_parameter("yaw_tol", 0.08)
        self.declare_parameter("require_stops", 1)
        self.truth = None
        self.tag_pose = None
        self.goal = None
        self.passes = 0
        self.failed = False
        self.create_subscription(Odometry, "ground_truth_odom", self._on_truth, 10)
        self.create_subscription(Odometry, "apriltag/odom", self._on_tag, 10)
        self.create_subscription(PoseStamped, "apriltag/goal", self._on_goal, 10)
        self.create_subscription(PoseStamped, "apriltag/arrived", self._on_arrived, 10)
        self.create_timer(2.0, self._report)
        self.get_logger().info("Supervisor started. Arrival is judged only on ground_truth_odom, not on the image.")

    def _on_truth(self, msg):
        quat = msg.pose.pose.orientation
        self.truth = (msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(quat))

    def _on_tag(self, msg):
        quat = msg.pose.pose.orientation
        self.tag_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, _yaw(quat))

    def _on_goal(self, msg):
        quat = msg.pose.orientation
        self.goal = (msg.pose.position.x, msg.pose.position.y, _yaw(quat))

    def _on_arrived(self, msg):
        quat = msg.pose.orientation
        goal = (msg.pose.position.x, msg.pose.position.y, _yaw(quat))
        self.goal = goal
        if self.truth is None:
            self.failed = True
            self.get_logger().error("SUPERVISE_FAIL no ground_truth_odom, cannot judge arrival")
            return
        dist, yaw_gap = _error(self.truth, goal)
        pos_tol = float(self.get_parameter("pos_tol").value)
        yaw_tol = float(self.get_parameter("yaw_tol").value)
        tx, ty, tyaw = self.truth
        if dist <= pos_tol and yaw_gap <= yaw_tol:
            self.passes += 1
            self.get_logger().info(
                f"SUPERVISE_PASS {self.passes} ground truth ({tx:.3f}, {ty:.3f}) yaw {tyaw:.3f} "
                f"{dist * 100:.1f} cm and {math.degrees(yaw_gap):.1f} deg from the goal"
            )
            need = int(self.get_parameter("require_stops").value)
            if self.passes >= need:
                self.get_logger().info(f"SUPERVISE_DONE {self.passes} stops reached on ground truth")
        else:
            self.failed = True
            self.get_logger().error(
                f"SUPERVISE_FAIL ground truth ({tx:.3f}, {ty:.3f}) yaw {tyaw:.3f} "
                f"goal ({goal[0]:.3f}, {goal[1]:.3f}) yaw {goal[2]:.3f} "
                f"error {dist * 100:.1f} cm {math.degrees(yaw_gap):.1f} deg"
            )

    def _report(self):
        if self.truth is None:
            self.get_logger().warn("SUPERVISE_WAIT no ground_truth_odom yet")
            return
        if self.tag_pose is None:
            self.get_logger().warn(
                f"SUPERVISE_WAIT ground truth ({self.truth[0]:.3f}, {self.truth[1]:.3f}), no AprilTag pose yet"
            )
            return
        dist, yaw_gap = _error(self.tag_pose, self.truth)
        goal = ""
        if self.goal is not None:
            gd, gy = _error(self.truth, self.goal)
            goal = f", ground truth is {gd * 100:.1f} cm and {math.degrees(gy):.1f} deg from the current goal"
        self.get_logger().info(
            f"SUPERVISE_TRACK localization differs from ground truth by {dist * 100:.1f} cm {math.degrees(yaw_gap):.1f} deg{goal}"
        )


def _error(pose, goal):
    dist = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
    yaw_gap = abs(_wrap(pose[2] - goal[2]))
    return dist, yaw_gap


def main():
    rclpy.init()
    node = AprilTagSupervise()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
