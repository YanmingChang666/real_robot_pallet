"""Publish embodiedStation joint feedback as /joint_states for the URDF model.

Reads the workstation HTTP API (default http://127.0.0.1:8000):
  GET /api/arm/state     left/right joint_deg[7]
  GET /api/waist/state   tilt.angle_deg, yaw.angle_deg, lift.height_mm

URDF names match robot_description/urdf/wheel_robot/wheel_robot.urdf.
Revolute joints are radians. linear_Link is metres above lift_zero_mm.
The waist URDF axes point along -Y and -Z, so pitch_sign and yaw_sign
default to -1.
"""

from __future__ import annotations

import json
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String

LEFT = [f"Link{i}_L_joint" for i in range(1, 8)]
RIGHT = [f"Link{i}_R_joint" for i in range(1, 8)]


class EmbodiedJointState(Node):
    def __init__(self):
        super().__init__("embodied_joint_state")
        self.declare_parameter("base_url", "http://127.0.0.1:8000")
        self.declare_parameter("client_path", "/home/nvidia/CYM")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("pitch_sign", -1.0)
        self.declare_parameter("yaw_sign", -1.0)
        self.declare_parameter("lift_zero_mm", 0.0)
        self.declare_parameter("timeout", 2.0)

        path = str(self.get_parameter("client_path").value)
        if path and path not in sys.path:
            sys.path.insert(0, path)
        from embodied_station import EmbodiedStation

        self.station = EmbodiedStation(
            str(self.get_parameter("base_url").value),
            timeout=float(self.get_parameter("timeout").value),
        )
        self.pub = self.create_publisher(
            JointState, str(self.get_parameter("joint_states_topic").value), 10
        )
        self.raw_pub = self.create_publisher(String, "/embodied/joint_feedback", 10)
        period = 1.0 / max(0.5, float(self.get_parameter("rate_hz").value))
        self.create_timer(period, self._poll)
        self.get_logger().info(
            f"embodiedStation joints {self.station.base_url} -> "
            f"{self.get_parameter('joint_states_topic').value}"
        )

    def _poll(self):
        # Stamp at the middle of the request: the joints were read somewhere in
        # it, and the localizer interpolates them at the camera image stamps.
        sent = self.get_clock().now()
        try:
            feedback = self.station.joint_feedback()
            received = self.get_clock().now()
        except Exception as error:
            self.get_logger().warn(f"joint feedback: {error}", throttle_duration_sec=5.0)
            return
        if not feedback:
            self.get_logger().warn(
                "embodiedStation returned no joint angles (arms and waist are disconnected); "
                "/joint_states is not published and the model stays at the URDF zeros",
                throttle_duration_sec=10.0,
            )
            return
        pitch_sign = float(self.get_parameter("pitch_sign").value)
        yaw_sign = float(self.get_parameter("yaw_sign").value)
        lift_zero = float(self.get_parameter("lift_zero_mm").value)
        names: list[str] = []
        positions: list[float] = []
        efforts: list[float] = []
        have_effort = False
        for name, item in feedback.items():
            if "deg" in item:
                scale = 1.0
                if name == "waist_pitch_Link":
                    scale = pitch_sign
                elif name == "waist_yaw_Link":
                    scale = yaw_sign
                position = math.radians(item["deg"]) * scale
            elif "mm" in item:
                position = (item["mm"] - lift_zero) / 1000.0
            else:
                continue
            names.append(name)
            positions.append(position)
            if "force" in item:
                have_effort = True
            efforts.append(float(item.get("force", 0.0)))
        if not names:
            return
        msg = JointState()
        middle = sent.nanoseconds + (received.nanoseconds - sent.nanoseconds) // 2
        msg.header.stamp = Time(nanoseconds=middle, clock_type=sent.clock_type).to_msg()
        msg.name = names
        msg.position = positions
        if have_effort:
            msg.effort = efforts
        self.pub.publish(msg)
        self.raw_pub.publish(String(data=json.dumps(feedback)))


def main(args=None):
    rclpy.init(args=args)
    node = EmbodiedJointState()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
