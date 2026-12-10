"""Repeat /cmd_vel on the chassis manual-move interface.

In-place yaw is not done with /driver/motor/SetMotorCmd. The Linkhou Move
module owns the wheel speeds: set manual mode, leave parking, then publish
geometry_msgs/TwistStamped on /move/ManualMoveCmd. linear.x/y are m/s and
angular.z is rad/s in base_link. A zero twist (the k key) stops the chassis.
"""

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from move.srv import SetControlMode, SetParkingMode
from rclpy.node import Node


class CmdVelMotor(Node):
    def __init__(self):
        super().__init__("cmd_vel_motor")
        self.declare_parameter("cmd_hz", 20.0)
        # 0: hold the last twist until a zero command. The keyboard node
        # publishes once per key, so a short timeout stops an in-place yaw.
        self.declare_parameter("timeout", 0.0)
        self.declare_parameter("max_linear", 0.15)
        self.declare_parameter("max_yaw", 0.4)
        self.declare_parameter("manual_mode", True)
        # Stopped: send this many zero twists, then go quiet. Streaming zeros at
        # cmd_hz forever cancels every other /move/ManualMoveCmd publisher (the
        # AprilTag navigator, DRIVE=1 calibration) and the chassis does not move.
        self.declare_parameter("idle_zeros", 10)
        self.idle_sent = 0
        self.pub = self.create_publisher(TwistStamped, "/move/ManualMoveCmd", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_twist, 10)
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_cmd = None
        if bool(self.get_parameter("manual_mode").value):
            self._enable_manual()
        period = 1.0 / max(1.0, float(self.get_parameter("cmd_hz").value))
        self.create_timer(period, self._publish)
        self.get_logger().info(
            "cmd_vel -> /move/ManualMoveCmd. i/, forward/back, J/L strafe, j/l yaw, k stop."
        )

    def _call(self, client, request, name):
        if not client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error(f"{name} is not available")
            return
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or future.result() is None:
            self.get_logger().error(f"{name} did not answer")
            return
        result = future.result()
        self.get_logger().info(f"{name}: code={result.error_code} {result.error_msg}")

    def _enable_manual(self):
        mode = self.create_client(SetControlMode, "/move/SetControlMode")
        request = SetControlMode.Request()
        request.mode = 1
        self._call(mode, request, "SetControlMode manual")
        parking = self.create_client(SetParkingMode, "/move/SetParkingMode")
        request = SetParkingMode.Request()
        request.enable = False
        self._call(parking, request, "SetParkingMode off")

    def _on_twist(self, msg: Twist):
        limit = float(self.get_parameter("max_linear").value)
        yaw_limit = float(self.get_parameter("max_yaw").value)
        self.vx = max(-limit, min(limit, float(msg.linear.x)))
        self.vy = max(-limit, min(limit, float(msg.linear.y)))
        self.wz = max(-yaw_limit, min(yaw_limit, float(msg.angular.z)))
        self.last_cmd = self.get_clock().now()

    def _moving(self):
        if abs(self.vx) + abs(self.vy) + abs(self.wz) <= 1.0e-4:
            return False
        timeout = float(self.get_parameter("timeout").value)
        if timeout <= 0.0 or self.last_cmd is None:
            return True
        age = (self.get_clock().now() - self.last_cmd).nanoseconds * 1.0e-9
        return age <= timeout

    def _publish(self):
        if not self._moving():
            self.vx = self.vy = self.wz = 0.0
            if self.idle_sent >= int(self.get_parameter("idle_zeros").value):
                return
            self.idle_sent += 1
        else:
            self.idle_sent = 0
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = self.vx
        msg.twist.linear.y = self.vy
        msg.twist.angular.z = self.wz
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = CmdVelMotor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.vx = node.vy = node.wz = 0.0
        node.last_cmd = None
        node.idle_sent = 0
        try:
            node._publish()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
