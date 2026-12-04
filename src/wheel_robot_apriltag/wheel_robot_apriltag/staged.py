"""AprilTag chassis motion for palletizing.

Each leg is a sequence of straight world-X or world-Y moves. The ceiling
AprilTag pose closes every corner and the final stop. The chassis yaws in
place only after its position is already on that stop. Nav2 is not used for
the path: its planner cuts diagonals and arcs.

Wheel commands during both stages go out as ``/cmd_vel`` so the running
``swerve_controller`` is the only publisher of the Isaac wheel topics.
"""

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration

from wheel_robot_apriltag.navigate import AprilTagNavigate
from wheel_robot_apriltag.waypoints import coarse_approach, tour


class StagedNavigate(AprilTagNavigate):
    def __init__(self):
        super().__init__()
        self.via_cmd_vel = True
        # Nav2's velocity smoother is the only publisher of /cmd_vel. Publishing
        # beside it makes the two twists alternate and the chassis hunts.
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel_nav", 10)
        self.declare_parameter("coarse_standoff", 0.45)
        self.declare_parameter("coarse_timeout", 90.0)
        self.declare_parameter("map_frame", "map")
        self._coarse_marker = self.create_publisher(PoseStamped, "apriltag/coarse_goal", 10)
        self._nav = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def run(self):
        count = int(self.get_parameter("max_boxes").value)
        if count <= 0:
            count = 18
        try:
            stops = tour(count)
        except Exception as error:
            self.get_logger().error(str(error))
            return
        self._log_stops(stops)
        self._publish_path(stops)
        if not bool(self.get_parameter("execute").value):
            self.get_logger().info("execute:=false, publishing the route only; the chassis stays still")
            self.sleep(0.3)
            return
        if not self._wait_pose(8.0):
            self.get_logger().error("No /apriltag/odom within 8 s. Press Play in the simulator and start apriltag_localize.")
            return
        self.get_logger().info(
            "Axis-aligned: each segment moves only along world X or Y, never reverses, and does not yaw."
            " Arrival is 3 cm and 0.05 rad, then yaw in place."
        )
        for stop in stops:
            where = "pickup" if stop.slot < 0 else f"layer {stop.layer + 1} slot {stop.slot}"
            self.get_logger().info(
                f"Straight to {where} ({stop.x:.2f}, {stop.y:.2f}), then yaw to {stop.yaw:.2f}"
            )
            self.goal_pub.publish(self._stamp((stop.x, stop.y, stop.yaw)))
            if not self._go(stop):
                self._stop_wheels()
                self.get_logger().error(f"Did not reach {where} ({stop.x:.3f}, {stop.y:.3f}) yaw {stop.yaw:.3f}")
                return
            self.arrived_pub.publish(self._stamp((stop.x, stop.y, stop.yaw)))
            base_x, base_y, base_yaw = self.pose
            self.get_logger().info(
                f"Arrived at {where}. Goal ({stop.x:.3f}, {stop.y:.3f}) yaw {stop.yaw:.3f},"
                f"measured ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f}"
            )
            self.sleep(float(self.get_parameter("dwell").value))
        self._stop_wheels()
        self.get_logger().info("All stops are done. Back at the pickup.")

    def _coarse(self, stop, where, standoff):
        x, y, yaw = coarse_approach(stop, standoff)
        self.get_logger().info(
            f"Coarse nav to {where} -> ({x:.2f}, {y:.2f}) yaw {yaw:.2f}, about 0.25 m tolerance"
        )
        marker = self._stamp((x, y, yaw))
        marker.header.frame_id = str(self.get_parameter("map_frame").value)
        self._coarse_marker.publish(marker)
        if not self._nav.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("navigate_to_pose was not available within 5 s. Start Nav2 first.")
            return False
        goal = NavigateToPose.Goal()
        goal.pose = marker
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        send = self._nav.send_goal_async(goal)
        if not self._wait_future(send, 5.0):
            self.get_logger().error("The coarse goal was not accepted")
            return False
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("Nav2 rejected the coarse goal")
            return False
        result = handle.get_result_async()
        timeout = float(self.get_parameter("coarse_timeout").value)
        if not self._wait_future(result, timeout):
            handle.cancel_goal_async()
            self.get_logger().error(f"Coarse navigation exceeded {timeout:.0f} s")
            return False
        status = result.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f"Coarse navigation reached the area of {where}")
            return True
        self.get_logger().warn(f"Coarse navigation finished with status {status}")
        return False

    def _wait_future(self, future, seconds):
        end = self.get_clock().now() + Duration(seconds=seconds)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if future.done():
                return True
        return future.done()


def main():
    rclpy.init()
    node = StagedNavigate()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
