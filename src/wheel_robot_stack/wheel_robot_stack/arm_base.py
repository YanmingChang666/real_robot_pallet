"""Where the arm bases are in the world, once the chassis is measured and the waist is in place.

Sequence at a stop (the waist and lift are moved by your own program):

  1. the navigator arrives; ``/apriltag/localize_stop`` -> apriltag_stop_localize
     measures base_link in the world -> ``/apriltag/stop_pose``
  2. your program moves the lift / waist pitch / waist yaw to the working posture
  3. this node waits until ``/joint_states`` shows the torso still for ``settle_s``,
     then (``relocalize``) asks stop_localize to measure once more: the head D435
     sits on waist_yaw_Link with both arms, so a measurement at the working
     posture carries the lift / waist errors the arms see too
  4. it publishes each arm base in the world and, from ``targets_file``, the
     end-effector targets of this stop in each arm base frame

The arm base of a side is the frame of its first joint (``Link1_L_joint`` /
``Link1_R_joint``) at zero, fixed on waist_yaw_Link: x ahead, y left, z up when
the waist is straight. World pose = base_link (measured) x torso chain at the
torso joints read back from W1 (not the commanded ones) x the joint origin.
If the vendor controller uses another base frame, give the fixed offset from
this one as ``arm_base_offset_L`` / ``_R`` (x, y, z, roll, pitch, yaw in m / deg).

Out:
  ``/arm_base/state`` (std_msgs/String, JSON; latched), ``/arm_base/left`` and
  ``/arm_base/right`` (PoseStamped in ``world``), TF ``world`` -> ``left_arm_base``
  / ``right_arm_base``. When the torso starts to move the state turns to
  ``{"ok": false, "why": "torso moving"}`` until it settles again; a chassis that
  drives off (``chassis_odom`` faster than ``still_speed``) clears it. Plan only
  with an ``ok`` state whose ``torso_deg`` is the posture you commanded.

Joint values follow the URDF: waist_yaw_Link turns about -z, so W1's yaw_deg is
its negative (w1_joint_bridge yaw_sign), and waist_pitch_Link < 0 bends forward.

The JSON, one entry per side:

    {"ok": true, "stop": "pickup", "chassis": [x, y, yaw_deg], "chassis_source": "relocalized",
     "torso": {"linear_Link": 0.189, "waist_pitch_Link": -0.4, "waist_yaw_Link": 0.0},
     "torso_deg": [lift_mm, pitch_deg, yaw_deg],
     "arms": {"L": {"frame": "left_arm_base", "xyz": [...], "quat_xyzw": [...], "rpy_deg": [...],
                    "matrix": [[...] x4],
                    "targets": [{"name": "above_box", "xyz": [...], "rpy_deg": [...], "quat_xyzw": [...]}]}}}

Targets file (YAML), end-effector (suction cup) poses in the world per stop:

    targets:
      pickup:
        - {name: above_box, side: L, xyz: [0.62, -1.55, 0.70], rpy_deg: [180, 0, 30]}
        - {name: on_box,    side: L, xyz: [0.62, -1.55, 0.575], rpy_deg: [180, 0, 30]}

Offline, without ROS (e.g. with the numbers stop_localize printed):

    ros2 run wheel_robot_stack arm_base --measured 0.062,-1.620,-0.01 --torso 189,-22.92,0 \\
        [--targets-file targets.yaml --stop pickup] [--target 0.62,-1.55,0.70,180,0,30]

Live:

    ros2 run wheel_robot_stack arm_base --ros-args -p targets_file:=$PWD/calib/arm_targets.yaml
"""

import argparse
import json
import math
import sys

import numpy as np
import yaml

from wheel_robot_stack.arm_remap import default_urdf
from wheel_robot_stack.chain import Chain, _rpy, _transform, chassis_transform

TORSO = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]
SIDES = {"L": ("Link1_L", "left_arm_base"), "R": ("Link1_R", "right_arm_base")}


def quat_xyzw(R):
    """Unit quaternion (x, y, z, w) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.copysign(z, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def rpy_deg(R):
    """Fixed-axis roll, pitch, yaw (deg) with R = Rz(yaw) Ry(pitch) Rx(roll), as in the URDF."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def pose_matrix(xyz, rpy_degrees):
    return _transform(_rpy(*(math.radians(v) for v in rpy_degrees)), [float(v) for v in xyz])


def describe(T):
    return {
        "xyz": [round(float(v), 5) for v in T[:3, 3]],
        "quat_xyzw": [round(float(v), 7) for v in quat_xyzw(T[:3, :3])],
        "rpy_deg": [round(v, 3) for v in rpy_deg(T[:3, :3])],
    }


class ArmBases:
    """World pose of each arm base from the chassis pose and the torso joints."""

    def __init__(self, urdf_path=None, offsets=None):
        with open(urdf_path or default_urdf(), encoding="utf-8") as handle:
            xml = handle.read()
        self.chains = {side: Chain(xml, "base_link", link) for side, (link, _frame) in SIDES.items()}
        self.offsets = {side: np.asarray(offsets[side], float) if offsets and side in offsets else np.eye(4)
                        for side in SIDES}

    def pose(self, side, chassis, torso, base_z=0.04):
        """4x4 world pose of ``side``'s arm base; ``chassis`` = (x, y, yaw rad) of base_link."""
        values = {n: float(torso.get(n, 0.0)) for n in TORSO}
        values[f"Link1_{side}_joint"] = 0.0  # the base frame is the joint frame before it turns
        return self.chains[side].fk(values, chassis_transform(*chassis, z=base_z)) @ self.offsets[side]

    def report(self, chassis, torso, targets=(), base_z=0.04, sides=("L", "R")):
        """``{"L": {...}, "R": {...}}``: each base in the world and ``targets`` in it."""
        arms = {}
        for side in sides:
            T = self.pose(side, chassis, torso, base_z)
            entry = {"frame": SIDES[side][1], **describe(T), "matrix": np.round(T, 6).tolist(), "targets": []}
            inverse = np.linalg.inv(T)
            for target in targets:
                if str(target.get("side", "L")).upper() != side:
                    continue
                local = inverse @ pose_matrix(target["xyz"], target.get("rpy_deg", [0.0, 0.0, 0.0]))
                entry["targets"].append({"name": target.get("name", ""), **describe(local)})
            arms[side] = entry
        return arms


def load_targets(path, stop):
    """End-effector targets (world) of ``stop`` from a targets file; [] without a file."""
    if not path:
        return []
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    table = data.get("targets", {})
    return list(table.get(stop, [])) if stop else []


def offset_matrix(text):
    """``x,y,z,roll,pitch,yaw`` (m, deg) -> 4x4; empty -> identity."""
    if not str(text).strip():
        return np.eye(4)
    v = [float(p) for p in str(text).split(",")]
    if len(v) != 6:
        raise ValueError(f"arm base offset needs x,y,z,roll,pitch,yaw: {text!r}")
    return pose_matrix(v[:3], v[3:])


def _print(result):
    c = result["chassis"]
    t = result["torso_deg"]
    print(f"chassis ({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.3f} deg)  lift {t[0]:.1f} mm  waist pitch {t[1]:+.2f} yaw {t[2]:+.2f} deg")
    for side, arm in result["arms"].items():
        x, y, z = arm["xyz"]
        r, p, w = arm["rpy_deg"]
        print(f"  {arm['frame']:<15} xyz ({x:+.4f}, {y:+.4f}, {z:+.4f})  rpy ({r:+.2f}, {p:+.2f}, {w:+.2f}) deg")
        for target in arm["targets"]:
            x, y, z = target["xyz"]
            r, p, w = target["rpy_deg"]
            print(f"    {target['name']:<18} in {arm['frame']}: ({x:+.4f}, {y:+.4f}, {z:+.4f})  rpy ({r:+.2f}, {p:+.2f}, {w:+.2f})")


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--measured", help="x,y,yaw_deg of base_link in the world (offline)")
    parser.add_argument("--torso", help="lift_mm,waist_pitch_deg,waist_yaw_deg (offline)")
    parser.add_argument("--target", action="append", default=[], help="x,y,z,roll,pitch,yaw (m, deg) in the world, left arm")
    parser.add_argument("--targets-file", default="")
    parser.add_argument("--stop", default="")
    parser.add_argument("--base-z", type=float, default=0.040)
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--offset-L", default="", help="vendor base frame in left_arm_base: x,y,z,r,p,y")
    parser.add_argument("--offset-R", default="")
    args, ros_args = parser.parse_known_args(argv)
    if not args.measured:
        return _node(ros_args)
    if not args.torso:
        parser.error("--measured needs --torso lift_mm,pitch_deg,yaw_deg")
    x, y, yaw = (float(v) for v in args.measured.split(","))
    lift, pitch, wyaw = (float(v) for v in args.torso.split(","))
    torso = {"linear_Link": lift / 1000.0, "waist_pitch_Link": math.radians(pitch), "waist_yaw_Link": math.radians(wyaw)}
    targets = load_targets(args.targets_file, args.stop)
    for i, text in enumerate(args.target):
        v = [float(p) for p in text.split(",")]
        targets.append({"name": f"target{i + 1}", "side": "L", "xyz": v[:3], "rpy_deg": v[3:6] if len(v) >= 6 else [0, 0, 0]})
    bases = ArmBases(args.urdf, {"L": offset_matrix(args.offset_L), "R": offset_matrix(args.offset_R)})
    chassis = (x, y, math.radians(yaw))
    result = {"chassis": [x, y, yaw], "torso_deg": [lift, pitch, wyaw],
              "arms": bases.report(chassis, torso, targets, args.base_z)}
    _print(result)
    return 0


def _node(ros_args):
    import rclpy
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster

    class ArmBaseNode(Node):
        def __init__(self):
            super().__init__("arm_base")
            p = self.declare_parameter
            p("urdf", "")
            p("world_frame", "world")
            p("base_z", 0.040)  # base_link above the floor, as tile_localize / stop_localize use
            p("sides", "L,R")
            p("targets_file", "")
            p("arm_base_offset_L", "")  # vendor base frame in left_arm_base: x,y,z,roll,pitch,yaw (m, deg)
            p("arm_base_offset_R", "")
            p("settle_s", 0.5)  # torso still this long before the bases are computed
            p("still_deg", 0.1)  # waist change allowed while settled
            p("still_mm", 1.0)  # lift change allowed while settled
            p("relocalize", True)  # measure the chassis again at the working posture
            p("relocalize_min_deg", 1.0)  # ... when the waist moved more than this since the measurement
            p("relocalize_min_mm", 10.0)  # ... or the lift more than this
            p("relocalize_timeout_s", 30.0)  # then use the first measurement
            p("chassis_odom", "/controller/odom")
            p("still_speed", 0.01)  # m/s or rad/s: a chassis faster than this invalidates the bases
            g = lambda name: self.get_parameter(name).value  # noqa: E731
            self.g = g
            self.bases = ArmBases(str(g("urdf")) or None,
                                  {"L": offset_matrix(g("arm_base_offset_L")), "R": offset_matrix(g("arm_base_offset_R"))})
            self.sides = [s.strip().upper() for s in str(g("sides")).split(",") if s.strip().upper() in SIDES]
            self.torso = None  # latest {name: value}
            self.history = []  # (t, torso) over the settle window
            self.stop = None  # {"stop", "chassis", "torso", "source"}
            self.pending = None  # relocalize request: (sent at, torso at the request)
            self.published = None  # torso of the last publish
            self.transforms = []  # TransformStamped of the last publish, re-sent every tick
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.state_pub = self.create_publisher(String, "/arm_base/state", latched)
            self.pose_pubs = {"L": self.create_publisher(PoseStamped, "/arm_base/left", latched),
                              "R": self.create_publisher(PoseStamped, "/arm_base/right", latched)}
            self.request_pub = self.create_publisher(String, "/apriltag/localize_stop", 10)
            self.tf = TransformBroadcaster(self)
            self.create_subscription(String, "/apriltag/stop_pose", self._on_stop_pose, 10)
            self.create_subscription(JointState, "/joint_states", self._on_joints, 50)
            self.create_subscription(Odometry, str(g("chassis_odom")), self._on_odom, 20)
            self.create_subscription(String, "/arm_base/request", lambda _m: self._update(force=True), 10)
            self.create_timer(0.1, self._update)
            self.get_logger().info(
                f"arm bases {self.sides}; waiting for /apriltag/stop_pose"
                + (f"; targets from {g('targets_file')}" if g("targets_file") else "")
            )

        def _now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def _on_joints(self, msg):
            values = {n: float(v) for n, v in zip(msg.name, msg.position) if n in TORSO}
            if not values:
                return
            self.torso = {**(self.torso or {n: 0.0 for n in TORSO}), **values}
            now = self._now()
            self.history.append((now, dict(self.torso)))
            keep = float(self.g("settle_s")) + 0.5
            while self.history and now - self.history[0][0] > keep:
                self.history.pop(0)

        def _settled(self):
            """The torso joints when they stayed within the tolerances for settle_s, else None."""
            if self.torso is None or not self.history:
                return None
            now = self._now()
            window = float(self.g("settle_s"))
            inside = [q for t, q in self.history if now - t <= window]
            if not self.history or now - self.history[0][0] < window or not inside:
                return None
            for name in TORSO:
                values = [q[name] for q in inside]
                limit = float(self.g("still_mm")) / 1000.0 if name == "linear_Link" else math.radians(float(self.g("still_deg")))
                if max(values) - min(values) > limit:
                    return None
            return dict(inside[-1])

        def _moved(self, a, b):
            if a is None or b is None:
                return True
            return (abs(a["linear_Link"] - b["linear_Link"]) * 1000.0 > float(self.g("relocalize_min_mm"))
                    or max(abs(a[n] - b[n]) for n in TORSO[1:]) > math.radians(float(self.g("relocalize_min_deg"))))

        def _on_odom(self, msg):
            t = msg.twist.twist
            speed = max(math.hypot(t.linear.x, t.linear.y), abs(t.angular.z))
            if self.stop is not None and speed > float(self.g("still_speed")):
                self.get_logger().info("chassis moving: arm bases cleared until the next stop_pose")
                self.stop = None
                self.pending = None
                self.published = None
                self.transforms = []
                self.state_pub.publish(String(data=json.dumps({"ok": False, "why": "chassis moving"})))

        def _on_stop_pose(self, msg):
            answer = json.loads(msg.data)
            if not answer.get("ok"):
                self.get_logger().warning(f"stop_pose not usable: {answer.get('why')}")
                if self.pending is not None:
                    self.get_logger().warning("re-measurement at the working posture failed: keeping the first one")
                    self.pending = None
                    self._update(force=True)
                return
            x, y, yaw = answer["measured"]
            settled = self._settled()
            source = "relocalized" if self.pending is not None else "stop_pose"
            self.stop = {"stop": answer.get("stop", ""), "chassis": (float(x), float(y), math.radians(float(yaw))),
                         "torso": settled or (dict(self.torso) if self.torso else None), "source": source,
                         "spread_mm": answer.get("spread_mm"), "d435_tilt_deg": answer.get("d435_tilt_deg")}
            self.pending = None
            self.published = None
            self.get_logger().info(f"chassis at '{self.stop['stop']}' ({source}): ({x:+.4f}, {y:+.4f}, {yaw:+.3f} deg)")
            self._update(force=True)

        def _update(self, force=False):
            if self.transforms:
                stamp = self.get_clock().now().to_msg()
                for tf in self.transforms:
                    tf.header.stamp = stamp
                self.tf.sendTransform(self.transforms)
            if self.stop is None:
                return
            torso = self._settled()
            if torso is None:
                if self.published is not None:
                    # the bases just published no longer hold: say so before anyone plans with them
                    self.published = None
                    self.state_pub.publish(String(data=json.dumps(
                        {"ok": False, "stop": self.stop["stop"], "why": "torso moving"})))
                return
            if self.pending is not None:
                if self._now() - self.pending[0] < float(self.g("relocalize_timeout_s")):
                    return
                self.get_logger().warning("no re-measurement at the working posture in time: keeping the first one")
                self.pending = None
                force = True
            if bool(self.g("relocalize")) and self.stop["source"] != "relocalized" and self._moved(torso, self.stop["torso"]):
                self.pending = (self._now(), torso)
                self.request_pub.publish(String(data=self.stop["stop"]))
                self.get_logger().info(f"torso at the working posture: measuring '{self.stop['stop']}' again")
                return
            if not force and self.published is not None and not self._moved(torso, self.published):
                return
            self._publish(torso)

        def _publish(self, torso):
            stop = self.stop
            targets = load_targets(str(self.g("targets_file")), stop["stop"])
            base_z = float(self.g("base_z"))
            arms = self.bases.report(stop["chassis"], torso, targets, base_z, self.sides)
            x, y, yaw = stop["chassis"]
            state = {
                "ok": True, "stop": stop["stop"], "chassis": [round(x, 4), round(y, 4), round(math.degrees(yaw), 3)],
                "chassis_source": stop["source"], "spread_mm": stop["spread_mm"], "d435_tilt_deg": stop["d435_tilt_deg"],
                "torso": {n: round(torso[n], 5) for n in TORSO},
                "torso_deg": [round(torso["linear_Link"] * 1000.0, 1), round(math.degrees(torso["waist_pitch_Link"]), 2),
                              round(math.degrees(torso["waist_yaw_Link"]), 2)],
                "arms": arms,
            }
            self.state_pub.publish(String(data=json.dumps(state)))
            stamp = self.get_clock().now().to_msg()
            world = str(self.g("world_frame"))
            self.transforms = []
            for side, arm in arms.items():
                pose = PoseStamped()
                pose.header.stamp = stamp
                pose.header.frame_id = world
                (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z) = arm["xyz"]
                q = arm["quat_xyzw"]
                (pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w) = q
                self.pose_pubs[side].publish(pose)
                tf = TransformStamped()
                tf.header = pose.header
                tf.child_frame_id = arm["frame"]
                (tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z) = arm["xyz"]
                (tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w) = q
                self.transforms.append(tf)
            self.tf.sendTransform(self.transforms)
            self.published = torso
            _print(state)

    rclpy.init(args=ros_args)
    node = ArmBaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
