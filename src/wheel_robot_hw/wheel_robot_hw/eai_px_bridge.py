"""Bridge ROS topics (Cyclone / domain 0) ↔ EAI-PX Backend HTTP (arms/torso).

Chassis Linkhou traffic stays on Cyclone DDS. This node never opens a second
ROS domain for Marvin; it talks to the local Backend on :8800 instead.

Typical:
  source tools/ros_env_real.sh
  # EAI-PX deploy/nx/start.sh already running
  ros2 launch wheel_robot_hw eai_px_bridge.launch.py
"""

from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from wheel_robot_hw.eai_px_client import EaiPxClient, EaiPxError

ARM_NAMES = [
    "Link1_L_joint", "Link2_L_joint", "Link3_L_joint", "Link4_L_joint",
    "Link5_L_joint", "Link6_L_joint", "Link7_L_joint",
    "Link1_R_joint", "Link2_R_joint", "Link3_R_joint", "Link4_R_joint",
    "Link5_R_joint", "Link6_R_joint", "Link7_R_joint",
]
TORSO_NAMES = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]


class EaiPxBridge(Node):
    def __init__(self):
        super().__init__("eai_px_bridge")
        self.declare_parameter("base_url", "http://127.0.0.1:8800")
        self.declare_parameter("owner", "real_robot_pallet")
        self.declare_parameter("auto_claim", True)
        self.declare_parameter("auto_enable_arms", False)
        self.declare_parameter("auto_enable_torso", False)
        self.declare_parameter("heartbeat_hz", 2.0)
        self.declare_parameter("state_hz", 20.0)
        self.declare_parameter("publish_joint_states", True)
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("arm_command_topic", "/eai/arm_command")
        self.declare_parameter("torso_command_topic", "/eai/torso_command")
        self.declare_parameter("left_suction_cmd_topic", "left_suction_cmd")
        self.declare_parameter("right_suction_cmd_topic", "right_suction_cmd")
        self.declare_parameter("left_suction_holding_topic", "left_suction_holding")
        self.declare_parameter("right_suction_holding_topic", "right_suction_holding")
        self.declare_parameter("suction_simulate_hold", True)

        self.client = EaiPxClient(
            base_url=str(self.get_parameter("base_url").value),
            owner=str(self.get_parameter("owner").value),
        )
        self._arm_target = None  # list[float] length 14 or None
        self._holding = {"left": False, "right": False}
        self._last_suction = {"left": False, "right": False}

        self.joint_pub = self.create_publisher(
            JointState, str(self.get_parameter("joint_states_topic").value), 10
        )
        self.status_pub = self.create_publisher(String, "/eai/status", 10)
        self.left_hold_pub = self.create_publisher(
            Bool, str(self.get_parameter("left_suction_holding_topic").value), 10
        )
        self.right_hold_pub = self.create_publisher(
            Bool, str(self.get_parameter("right_suction_holding_topic").value), 10
        )

        self.create_subscription(
            JointState, str(self.get_parameter("arm_command_topic").value), self._on_arm_cmd, 10
        )
        self.create_subscription(
            JointState, str(self.get_parameter("torso_command_topic").value), self._on_torso_cmd, 10
        )
        self.create_subscription(
            Bool, str(self.get_parameter("left_suction_cmd_topic").value),
            lambda m: self._on_suction("left", m), 10,
        )
        self.create_subscription(
            Bool, str(self.get_parameter("right_suction_cmd_topic").value),
            lambda m: self._on_suction("right", m), 10,
        )

        self.create_service(Trigger, "~/claim", self._srv_claim)
        self.create_service(Trigger, "~/enable_arms", self._srv_enable_arms)
        self.create_service(Trigger, "~/disable_arms", self._srv_disable_arms)
        self.create_service(Trigger, "~/stop", self._srv_stop)
        self.create_service(Trigger, "~/release", self._srv_release)

        hb = float(self.get_parameter("heartbeat_hz").value)
        st = float(self.get_parameter("state_hz").value)
        if hb > 0:
            self.create_timer(1.0 / hb, self._heartbeat)
        if st > 0:
            self.create_timer(1.0 / st, self._poll_state)

        self.get_logger().info(
            f"EAI-PX bridge → {self.client.base_url} owner={self.client.owner}"
        )
        if bool(self.get_parameter("auto_claim").value):
            self._safe(lambda: self.client.claim(self.client.owner), "claim")
        if bool(self.get_parameter("auto_enable_arms").value):
            self._safe(lambda: self.client.enable("arms"), "enable arms")
        if bool(self.get_parameter("auto_enable_torso").value):
            self._safe(lambda: self.client.enable("torso"), "enable torso")

    def _safe(self, fn, what):
        try:
            result = fn()
            self.get_logger().info(f"{what}: ok")
            return result
        except EaiPxError as error:
            self.get_logger().error(f"{what} failed: {error}")
            return None

    def _heartbeat(self):
        try:
            self.client.heartbeat()
        except EaiPxError as error:
            self.get_logger().warn(f"heartbeat: {error}", throttle_duration_sec=5.0)

    def _poll_state(self):
        try:
            payload = self.client.state()
        except EaiPxError as error:
            self.get_logger().warn(f"state: {error}", throttle_duration_sec=5.0)
            self.status_pub.publish(String(data=f'{{"ok":false,"error":"{error}"}}'))
            return

        if bool(self.get_parameter("publish_joint_states").value):
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            obs = payload.get("observation") or {}
            names = list(obs.get("names") or [])
            values = list(obs.get("values") or [])
            if names and values and len(names) == len(values):
                msg.name = names
                msg.position = [float(v) for v in values]
            else:
                joints = payload.get("joints") or {}
                msg.name = list(joints.get("name") or [])
                msg.position = [float(v) for v in (joints.get("position") or [])]
            torso = payload.get("torso") or {}
            t_names = list(torso.get("names") or torso.get("name") or [])
            t_vals = list(torso.get("values") or torso.get("position") or [])
            if t_names and t_vals and len(t_names) == len(t_vals):
                msg.name.extend(t_names)
                msg.position.extend(float(v) for v in t_vals)
            if msg.name:
                self.joint_pub.publish(msg)

        hw = payload.get("hardware") or {}
        self.status_pub.publish(
            String(
                data=(
                    f'{{"ok":true,"enabled":{str(bool(hw.get("enabled"))).lower()},'
                    f'"stopped":{str(bool(hw.get("stopped"))).lower()}}}'
                )
            )
        )

        # Keep suction holding latched while simulate mode is on.
        if bool(self.get_parameter("suction_simulate_hold").value):
            self.left_hold_pub.publish(Bool(data=self._holding["left"]))
            self.right_hold_pub.publish(Bool(data=self._holding["right"]))

    def _on_arm_cmd(self, msg: JointState):
        by_name = {n: float(p) for n, p in zip(msg.name, msg.position)}
        if not by_name:
            return
        # Prefer named command API (partial updates).
        try:
            self.client.command_positions(by_name)
        except EaiPxError as error:
            # Fallback: full 14-vector if describe/state provides a baseline.
            self.get_logger().warn(f"arm command_positions failed ({error}); trying full action vector")
            try:
                state = self.client.state()
                obs = state.get("observation") or {}
                names = list(obs.get("names") or ARM_NAMES)
                values = [float(v) for v in (obs.get("values") or [0.0] * len(names))]
                index = {n: i for i, n in enumerate(names)}
                for name, value in by_name.items():
                    if name in index:
                        values[index[name]] = value
                self.client.action(values)
            except EaiPxError as error2:
                self.get_logger().error(f"arm command failed: {error2}")

    def _on_torso_cmd(self, msg: JointState):
        positions = {n: float(p) for n, p in zip(msg.name, msg.position)}
        if not positions:
            return
        try:
            self.client.torso_command(positions)
        except EaiPxError as error:
            self.get_logger().error(f"torso command failed: {error}")

    def _on_suction(self, side: str, msg: Bool):
        commanded = bool(msg.data)
        self._last_suction[side] = commanded
        if bool(self.get_parameter("suction_simulate_hold").value):
            # Stub: treat "closed/on" as holding. Replace with real IO later.
            self._holding[side] = commanded
            self.get_logger().warn(
                f"{side} suction cmd={commanded} (SIMULATED hold; wire real IO before production)",
                throttle_duration_sec=2.0,
            )
        else:
            self.get_logger().error(
                f"{side} suction cmd={commanded} but suction_simulate_hold:=false and no IO driver is configured"
            )

    def _srv_claim(self, _req, res):
        try:
            self.client.claim(self.client.owner)
            res.success, res.message = True, "claimed"
        except EaiPxError as error:
            res.success, res.message = False, str(error)
        return res

    def _srv_enable_arms(self, _req, res):
        try:
            self.client.enable("arms")
            res.success, res.message = True, "arms enabled"
        except EaiPxError as error:
            res.success, res.message = False, str(error)
        return res

    def _srv_disable_arms(self, _req, res):
        try:
            self.client.disable("arms")
            res.success, res.message = True, "arms disabled"
        except EaiPxError as error:
            res.success, res.message = False, str(error)
        return res

    def _srv_stop(self, _req, res):
        try:
            self.client.stop("eai_px_bridge stop service")
            res.success, res.message = True, "stopped"
        except EaiPxError as error:
            res.success, res.message = False, str(error)
        return res

    def _srv_release(self, _req, res):
        try:
            self.client.release()
            res.success, res.message = True, "released"
        except EaiPxError as error:
            res.success, res.message = False, str(error)
        return res


def main(args=None):
    rclpy.init(args=args)
    node = EaiPxBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.client.release()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
