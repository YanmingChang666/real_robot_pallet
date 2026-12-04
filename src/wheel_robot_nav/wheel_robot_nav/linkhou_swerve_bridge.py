"""Bridge Isaac-style swerve topics to Linkhou driver motor topics.

Subscribes
  /isaac_wheel_steer  (JointState position, rad)
  /isaac_wheel_drive  (JointState velocity, rad/s)
  /driver/motor/Data  (driver/MotorsData)

Publishes
  /driver/motor/SetMotorCmd  (driver/SetMotorCmd)
  /isaac_joint_states        (JointState, for tile_navigate steer alignment)

Linkhou interface (vendor robot software interface doc, section 2.2):
  wheel: mode 0 speed [m/s]; steer: mode 1 position [rad]
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from driver.msg import MotorCmdData, MotorsData, SetMotorCmd
from wheel_robot_nav.kinematics import MODULES, WHEEL_RADIUS


class LinkhouSwerveBridge(Node):
    def __init__(self):
        super().__init__("linkhou_swerve_bridge")
        self.declare_parameter("wheel_ids", [0, 1, 2, 3])
        self.declare_parameter("steer_ids", [0, 1, 2, 3])
        self.declare_parameter("max_wheel_speed", 1.0)
        self.declare_parameter("command_hz", 50.0)
        self.declare_parameter("frame_id", "base_link")
        # If true, invert each module's rolling speed when converting rad/s -> m/s.
        self.declare_parameter("invert_drive", [False, False, False, False])

        self.wheel_ids = [int(v) for v in self.get_parameter("wheel_ids").value]
        self.steer_ids = [int(v) for v in self.get_parameter("steer_ids").value]
        if len(self.wheel_ids) != 4 or len(self.steer_ids) != 4:
            raise ValueError("wheel_ids and steer_ids must each have 4 entries")
        self.invert = [bool(v) for v in self.get_parameter("invert_drive").value]
        while len(self.invert) < 4:
            self.invert.append(False)

        self.steer_cmd = [0.0, 0.0, 0.0, 0.0]
        self.drive_cmd = [0.0, 0.0, 0.0, 0.0]
        self.have_cmd = False

        sensor = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        reliable = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.cmd_pub = self.create_publisher(SetMotorCmd, "driver/motor/SetMotorCmd", reliable)
        self.joint_pub = self.create_publisher(JointState, "isaac_joint_states", reliable)
        self.create_subscription(JointState, "isaac_wheel_steer", self._on_steer, 10)
        self.create_subscription(JointState, "isaac_wheel_drive", self._on_drive, 10)
        self.create_subscription(MotorsData, "driver/motor/Data", self._on_motors, sensor)

        period = 1.0 / max(1.0, float(self.get_parameter("command_hz").value))
        self.create_timer(period, self._publish_cmd)
        self.get_logger().info(
            "Linkhou swerve bridge: isaac_wheel_* -> /driver/motor/SetMotorCmd; "
            "/driver/motor/Data -> /isaac_joint_states"
        )

    def _on_steer(self, msg: JointState):
        by_name = {name: float(pos) for name, pos in zip(msg.name, msg.position)}
        for index, (steer_name, _, _, _, _) in enumerate(MODULES):
            if steer_name in by_name:
                self.steer_cmd[index] = by_name[steer_name]
            else:
                short = steer_name.rsplit("/", 1)[-1]
                if short in by_name:
                    self.steer_cmd[index] = by_name[short]
        self.have_cmd = True

    def _on_drive(self, msg: JointState):
        by_name = {}
        for name, vel in zip(msg.name, msg.velocity if msg.velocity else []):
            by_name[name] = float(vel)
            by_name[name.rsplit("/", 1)[-1]] = float(vel)
        for index, (_, drive_name, _, _, _) in enumerate(MODULES):
            if drive_name in by_name:
                self.drive_cmd[index] = by_name[drive_name]
            else:
                short = drive_name.rsplit("/", 1)[-1]
                if short in by_name:
                    self.drive_cmd[index] = by_name[short]
        self.have_cmd = True

    def _publish_cmd(self):
        if not self.have_cmd:
            return
        max_speed = float(self.get_parameter("max_wheel_speed").value)
        msg = SetMotorCmd()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = str(self.get_parameter("frame_id").value)
        wheels = []
        steers = []
        for index in range(4):
            _, _, _, _, sign = MODULES[index]
            # isaac drive is joint rad/s; Linkhou wheel speed is m/s along the tire.
            speed_mps = sign * self.drive_cmd[index] * WHEEL_RADIUS
            if self.invert[index]:
                speed_mps = -speed_mps
            speed_mps = max(-max_speed, min(max_speed, speed_mps))

            wheel = MotorCmdData()
            wheel.id = self.wheel_ids[index]
            wheel.mode = 0  # speed
            wheel.speed = float(speed_mps)
            wheel.position = 0.0
            wheels.append(wheel)

            steer = MotorCmdData()
            steer.id = self.steer_ids[index]
            steer.mode = 1  # position
            steer.speed = 0.0
            steer.position = float(self.steer_cmd[index])
            steers.append(steer)
        msg.wheel_data = wheels
        msg.steer_data = steers
        self.cmd_pub.publish(msg)

    def _on_motors(self, msg: MotorsData):
        """Publish URDF joint names so tile_navigate can wait for steer alignment."""
        steer_by_id = {int(m.id): float(m.position) for m in msg.steer_data}
        drive_by_id = {int(m.id): float(m.speed) for m in msg.wheel_data}
        out = JointState()
        out.header = msg.header
        out.name = []
        out.position = []
        out.velocity = []
        for index, (steer_name, drive_name, _, _, sign) in enumerate(MODULES):
            steer_id = self.steer_ids[index]
            wheel_id = self.wheel_ids[index]
            steer_rad = steer_by_id.get(steer_id, self.steer_cmd[index])
            # wheel feedback speed is m/s -> joint rad/s
            speed_mps = drive_by_id.get(wheel_id, 0.0)
            if self.invert[index]:
                speed_mps = -speed_mps
            joint_vel = (speed_mps / WHEEL_RADIUS) / sign if abs(sign) > 1e-9 else 0.0
            out.name.append(steer_name)
            out.position.append(steer_rad)
            out.velocity.append(0.0)
            out.name.append(drive_name)
            out.position.append(0.0)
            out.velocity.append(float(joint_vel))
        self.joint_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = LinkhouSwerveBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
