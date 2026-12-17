"""Publish W1 arm, waist, and lift feedback as /joint_states for RViz.

W1 runs on FastRTPS domain 23 (kunpeng runtime_env.sh) and publishes JSON
strings. This navigation workspace uses CycloneDDS domain 0 and draws the URDF
from sensor_msgs/JointState.
One process cannot speak both middlewares, so the bridge keeps the caller's ROS
environment and spawns a tap that only subscribes on the W1 domain. The tap
writes each snapshot to the bridge over a pipe. Nothing here enables a servo
or sends a motion command.

URDF names match robot_description/urdf/wheel_robot/wheel_robot.urdf.
Revolute joints are radians. linear_Link is metres above lift_zero_mm.
The lift's lowest stop is lift_min_m (0.02 m, as in the URDF): below it the
column hits the frame. This bridge cannot stop the lift; it warns when the
feedback is below that stop, which means the W1 lift limit is not set.
The waist pitch joint axis is (0, -1, 0). W1's positive tilt is a forward
bend, and that already matches the URDF once the degrees are used as-is.
pitch_sign therefore defaults to +1. yaw_sign stays -1 because the yaw axis
is (0, 0, -1).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time

LEFT = [f"Link{i}_L_joint" for i in range(1, 8)]
RIGHT = [f"Link{i}_R_joint" for i in range(1, 8)]
PITCH = "waist_pitch_Link"
YAW = "waist_yaw_Link"
LIFT = "linear_Link"
# Lowest lift stop above lift_zero_mm, metres. Same as the URDF lower limit.
LIFT_MIN_M = 0.02


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _arm_joints(arm, names):
    if not isinstance(arm, dict) or not arm.get("feedback_valid"):
        return []
    joint = arm.get("joint") if isinstance(arm.get("joint"), dict) else {}
    degrees = joint.get("joints_deg")
    if not isinstance(degrees, list) or len(degrees) < len(names):
        return []
    joints = []
    for name, degree in zip(names, degrees):
        number = _finite(degree)
        if number is None:
            return []
        joints.append((name, math.radians(number)))
    return joints


def _axis_deg(body, name, legacy_key, legacy_valid):
    """Degrees from kunpeng /W1/waist/state, or the older /W1/body/state waist object."""
    axis = body.get(name) if isinstance(body.get(name), dict) else None
    if axis is not None and axis.get("feedback_valid") is True:
        return _finite(axis.get("angle_deg"))
    waist = body.get("waist") if isinstance(body.get("waist"), dict) else {}
    if waist.get(legacy_valid) is True:
        return _finite(waist.get(legacy_key))
    return None


def _body_joints(body, pitch_sign, yaw_sign, lift_zero_mm):
    if not isinstance(body, dict):
        return []
    joints = []
    tilt = _axis_deg(body, "tilt", "tilt_deg", "tilt_valid")
    yaw = _axis_deg(body, "yaw", "yaw_deg", "yaw_valid")
    if tilt is not None:
        joints.append((PITCH, math.radians(tilt * pitch_sign)))
    if yaw is not None:
        joints.append((YAW, math.radians(yaw * yaw_sign)))
    lift = body.get("lift") if isinstance(body.get("lift"), dict) else {}
    height = _finite(lift.get("height_mm"))
    if lift.get("feedback_valid") and height is not None:
        joints.append((LIFT, (height - lift_zero_mm) / 1000.0))
    return joints


def joints_from_w1(arm, body, pitch_sign=1.0, yaw_sign=-1.0, lift_zero_mm=0.0):
    """Return (name, radians-or-metres) pairs for whichever feedback is valid."""
    joints = []
    if isinstance(arm, dict):
        joints.extend(_arm_joints(arm.get("left_arm"), LEFT))
        joints.extend(_arm_joints(arm.get("right_arm"), RIGHT))
    joints.extend(_body_joints(body, pitch_sign, yaw_sign, lift_zero_mm))
    return joints


def _loads_state(raw):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def tap_main():
    """Subscribe on the process ROS domain and write one JSON object per line."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    argv = [arg for arg in sys.argv if arg != "--tap"]
    rclpy.init(args=argv)
    node = Node("w1_joint_tap")
    node.declare_parameter("arm_topic", "/W1/arm/state")
    node.declare_parameter("body_topic", "/W1/waist/state")

    def emit(source, message):
        state = _loads_state(message.data)
        if state is None:
            return
        sys.stdout.write(json.dumps({"source": source, "state": state}, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    node.create_subscription(String, str(node.get_parameter("arm_topic").value), lambda msg: emit("arm", msg), 10)
    node.create_subscription(String, str(node.get_parameter("body_topic").value), lambda msg: emit("body", msg), 10)
    node.get_logger().info(
        f"tap {node.get_parameter('arm_topic').value} and {node.get_parameter('body_topic').value}"
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


KUNPENG = os.environ.get("W1_ROOT", "/home/nvidia/kunpeng")


def _tap_process(domain_id, arm_topic, body_topic):
    """Subscribe with kunpeng's ROS, not the navigation CycloneDDS environment.

    The W1 stack is Python 3.12 on FastRTPS domain 23. Sourcing runtime_env.sh
    and the release local_setup.bash is what makes those topics visible.
    """
    script = """
set -eo pipefail
set +u
cd "$W1_ROOT"
source ./runtime_env.sh
source "$RELEASE/ros/install/local_setup.bash"
set -u
unset CYCLONEDDS_URI
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="$W1_DOMAIN_ID"
export ROS_LOCALHOST_ONLY=0
export PYTHONUNBUFFERED=1
export ROS_DISABLE_DAEMON=1
exec python3 "$TAP_PY" --tap --ros-args -p "arm_topic:=$ARM_TOPIC" -p "body_topic:=$BODY_TOPIC"
"""
    env = os.environ.copy()
    env.pop("CYCLONEDDS_URI", None)
    env.update(
        {
            "W1_ROOT": KUNPENG,
            "W1_DOMAIN_ID": str(domain_id),
            "TAP_PY": os.path.abspath(__file__),
            "ARM_TOPIC": arm_topic,
            "BODY_TOPIC": body_topic,
        }
    )
    return subprocess.Popen(
        ["bash", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        bufsize=1,
    )


def bridge_main(args=None):
    """Publish /joint_states in the caller's ROS environment."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init(args=args)
    node = Node("w1_joint_bridge")
    node.declare_parameter("arm_topic", "/W1/arm/state")
    node.declare_parameter("body_topic", "/W1/waist/state")
    node.declare_parameter("joint_states_topic", "/joint_states")
    node.declare_parameter("pitch_sign", 1.0)
    node.declare_parameter("yaw_sign", -1.0)
    node.declare_parameter("lift_zero_mm", 0.0)
    node.declare_parameter("lift_min_m", LIFT_MIN_M)
    node.declare_parameter("rate_hz", 20.0)
    node.declare_parameter("w1_domain_id", 23)
    node.declare_parameter("stale_s", 2.0)

    arm_topic = str(node.get_parameter("arm_topic").value)
    body_topic = str(node.get_parameter("body_topic").value)
    publisher = node.create_publisher(JointState, str(node.get_parameter("joint_states_topic").value), 10)
    latest = {"arm": None, "body": None}
    updated = {"arm": None, "body": None}
    seen = {"arm": False, "body": False}
    lock = threading.Lock()

    tap = _tap_process(int(node.get_parameter("w1_domain_id").value), arm_topic, body_topic)

    def read_stdout():
        assert tap.stdout is not None
        for line in tap.stdout:
            try:
                payload = json.loads(line)
            except (TypeError, ValueError):
                continue
            source = payload.get("source")
            state = payload.get("state")
            if source not in latest or not isinstance(state, dict):
                continue
            # Keep the last valid snapshot. An error frame must not wipe it.
            if source == "arm" and not (_arm_joints(state.get("left_arm"), LEFT) or _arm_joints(state.get("right_arm"), RIGHT)):
                continue
            if source == "body" and not _body_joints(state, 1.0, 1.0, 0.0):
                continue
            with lock:
                latest[source] = state
                updated[source] = time.monotonic()
                if not seen[source]:
                    seen[source] = True
                    node.get_logger().info(f"receiving {source} feedback")

    def read_stderr():
        assert tap.stderr is not None
        for line in tap.stderr:
            text = line.strip()
            if text:
                node.get_logger().info(f"tap: {text}")

    threading.Thread(target=read_stdout, daemon=True).start()
    threading.Thread(target=read_stderr, daemon=True).start()
    node.get_logger().info(
        f"W1 domain {node.get_parameter('w1_domain_id').value} -> "
        f"{node.get_parameter('joint_states_topic').value} (read only)"
    )

    def publish():
        if tap.poll() is not None:
            node.get_logger().error("W1 tap exited", throttle_duration_sec=5.0)
            return
        now = time.monotonic()
        stale_s = float(node.get_parameter("stale_s").value)
        with lock:
            arm = latest["arm"] if updated["arm"] is not None and now - updated["arm"] <= stale_s else None
            body = latest["body"] if updated["body"] is not None and now - updated["body"] <= stale_s else None
        joints = joints_from_w1(
            arm,
            body,
            pitch_sign=float(node.get_parameter("pitch_sign").value),
            yaw_sign=float(node.get_parameter("yaw_sign").value),
            lift_zero_mm=float(node.get_parameter("lift_zero_mm").value),
        )
        if not joints:
            return
        lift_min = float(node.get_parameter("lift_min_m").value)
        for name, position in joints:
            if name == LIFT and position < lift_min - 0.002:
                node.get_logger().warn(
                    f"lift at {position * 1000.0:.1f} mm, below its {lift_min * 1000.0:.0f} mm stop: "
                    "set the W1 lift lower limit to lift_zero_mm + 20 mm",
                    throttle_duration_sec=5.0,
                )
        message = JointState()
        message.header.stamp = node.get_clock().now().to_msg()
        message.name = [name for name, _position in joints]
        message.position = [position for _name, position in joints]
        publisher.publish(message)

    period = 1.0 / max(1.0, float(node.get_parameter("rate_hz").value))
    node.create_timer(period, publish)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if tap.poll() is None:
            tap.terminate()
            try:
                tap.wait(timeout=2)
            except subprocess.TimeoutExpired:
                tap.kill()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args=None):
    if "--tap" in sys.argv:
        tap_main()
    else:
        bridge_main(args)


if __name__ == "__main__":
    main()
