"""Capture, solve and check the head-D435 mount calibration (see d435_calib.py).

Modes (parameter ``mode``)
* ``check``     (daily, ~30 s): park facing the calibration wall, 0.9-1.4 m away.
  Two still captures; both cameras must put the chassis in the same place
  with the stored calibration. Exit code 0 = PASS, 1 = FAIL.
* ``calibrate`` (when check fails or the camera was touched, ~15 min): drive
  the chassis between stops; every time robot and images are still at a new
  stop it captures, prints what is still missing, and solves at
  ``target_captures``. Ctrl-C solves early (at least ``min_captures``).
* ``solve``: re-solve the saved captures file without the robot.

Nothing here commands the chassis. With ``torso_offsets`` (e.g.
``"0.03,0,0;0,-0.05,0;0,0,0.12"`` = lift m, pitch rad, yaw rad per pose) it
also steps the waist at each stop through /eai/torso_command, capturing each
pose, and returns it; the waist only moves when that is set.
"""

import collections
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState

from wheel_robot_apriltag import d435_calib as dc
from wheel_robot_apriltag.localize import _gray
from wheel_robot_apriltag.tag_fusion import Detector, camera_in_base, default_intrinsics, solve_tag
from wheel_robot_apriltag.urdf_chain import CONFIG_DIR, Chain

TARGETS = CONFIG_DIR / "calib_targets.json"


def load_camera_yaml(path):
    """``(K, D, width, height)`` from a ROS camera_calibration YAML (ost.yaml)."""
    with open(path) as handle:
        data = yaml.safe_load(handle)
    K = np.array(data["camera_matrix"]["data"], float).reshape(3, 3)
    D = np.array(data["distortion_coefficients"]["data"], float)
    return K, D, int(data["image_width"]), int(data["image_height"])


def _topic(raw):
    text = str(raw).strip()
    return "" if text.lower() in ("", "none", "null", "off", "-") else text


class CameraSource:
    """Intrinsics for one camera: CameraInfo, else a calibration YAML, else the map default."""

    def __init__(self, name, map_camera, yaml_path):
        self.name = name
        self.map_camera = dict(map_camera)
        self.K = self.D = None
        self.source = None
        if yaml_path:
            self.K, self.D, self.width, self.height = load_camera_yaml(yaml_path)
            self.source = f"yaml {yaml_path}"

    def on_info(self, msg):
        if self.source and self.source.startswith("yaml"):
            return
        if msg.k[0] > 1.0:
            self.K = np.array(msg.k, float).reshape(3, 3)
            self.D = np.array(msg.d, float) if len(msg.d) else np.zeros(5)
            self.source = "camera_info"

    def on_image_size(self, width, height):
        if self.source is None or self.source.startswith("map"):
            camera = dict(self.map_camera, width=float(width), height=float(height))
            self.K, self.D = default_intrinsics(camera), np.zeros(5)
            self.source = f"map default ({width}x{height}): calibrate the lens for real accuracy"


class D435CalibNode(Node):
    def __init__(self):
        super().__init__("d435_calib")
        p = self.declare_parameter
        p("mode", "check")
        p("map_path", "")
        p("targets_path", str(TARGETS))
        p("chain_urdf", "")
        p("output", "")  # calibration result JSON
        p("captures_file", "")  # raw captures of this session
        p("front_image", "/driver/camera/front_cam/image/Data")
        p("front_info", "")
        p("front_camera_yaml", "")
        p("d435_image", "/driver/camera/d435/image/Data")
        p("d435_info", "/driver/camera/d435/camera_info")
        p("d435_camera_yaml", "")
        p("joint_states_topic", "/joint_states")
        p("assume_zero_joints", False)
        p("flip_vertical", False)
        p("target_captures", 24)
        p("min_captures", 10)
        p("check_captures", 2)
        p("stable_seconds", 1.0)
        p("stable_px", 0.5)
        p("min_move", 0.08)
        p("min_turn_deg", 6.0)
        p("min_joint_change", 0.03)
        p("torso_offsets", "")
        p("torso_topic", "/eai/torso_command")
        p("max_planar_mm", 10.0)
        p("max_yaw_deg", 0.3)
        p("holdout_every", 5)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.mode = str(g("mode"))
        self.targets = json.loads(Path(str(g("targets_path"))).read_text())
        self.ids = set(self.targets["wall_ids"]) | set(self.targets["floor_ids"])
        self.chain = Chain(str(g("chain_urdf")) or None)
        self.output = Path(str(g("output"))) if str(g("output")) else None
        self.captures_file = Path(str(g("captures_file"))) if str(g("captures_file")) else None
        self.done = False
        self.exit_code = 0
        if self.mode == "solve":
            return
        map_path = str(g("map_path"))
        from wheel_robot_apriltag.tile_map import TileMap

        cameras = TileMap(map_path or None).cameras
        self.base_T_front = camera_in_base(cameras["front_cam"])
        self.cams = {
            dc.FRONT: CameraSource(dc.FRONT, cameras["front_cam"], str(g("front_camera_yaml"))),
            dc.D435: CameraSource(dc.D435, cameras["d435"], str(g("d435_camera_yaml"))),
        }
        self.detector = Detector()
        self.frames = {dc.FRONT: collections.deque(), dc.D435: collections.deque()}
        self.joint_history = collections.deque()
        self.joints = None
        self.session = dc.Session(
            cameras={},
            base_T_front=self.base_T_front,
            tag_sizes={t["id"]: t["size"] for t in self.targets["tags"]},
            wall_ids=self.targets["wall_ids"],
            chain_urdf=str(self.chain.path),
        )
        self.signatures = []  # (front wall-tag poses by id, joints, chassis-only?)
        self.torso_plan = []
        self.torso_home = None
        self.torso_target = None
        self.last_report = 0.0
        self.result = None
        if self.mode == "check":
            if self.output is None or not self.output.exists():
                self.get_logger().error(f"no calibration at {self.output}: run calibrate first")
                self.done, self.exit_code = True, 2
                return
            self.result = json.loads(self.output.read_text())
        sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        for name, image_param, info_param in ((dc.FRONT, "front_image", "front_info"), (dc.D435, "d435_image", "d435_info")):
            image_topic = _topic(g(image_param))
            if not image_topic:
                raise RuntimeError(f"{image_param} is empty: both cameras are needed")
            self.create_subscription(Image, image_topic, lambda m, n=name: self._on_image(n, m), sensor)
            info_topic = _topic(g(info_param))
            if info_topic:
                self.create_subscription(CameraInfo, info_topic, self.cams[name].on_info, sensor)
        self.create_subscription(JointState, str(g("joint_states_topic")), self._on_joints, 20)
        self.torso_pub = self.create_publisher(JointState, str(g("torso_topic")), 10)
        self.create_timer(0.2, self._tick)
        offsets = [o for o in str(g("torso_offsets")).split(";") if o.strip()]
        self.torso_offsets = [dict(zip(self.chain.names, (float(v) for v in o.split(",")))) for o in offsets]
        self._say(
            f"mode {self.mode}: tags {sorted(self.ids)}; torso joints {self.chain.names} from "
            f"{g('joint_states_topic')}; result {self.output}"
        )
        if self.mode == "calibrate":
            self._say(
                "Drive the chassis between stops facing the calibration wall, 0.9-1.5 m away, sideways +/-0.2 m, "
                "turned up to +/-15 deg. Stop for ~2 s at each; capture is automatic."
                + (" The waist steps through torso_offsets at each stop." if self.torso_offsets else
                   " Also change the waist pose between some stops (lift/pitch/yaw) so the mount separates from the joints.")
            )
        else:
            self._say("Park facing the calibration wall 0.9-1.4 m away and hold still.")

    # -- inputs ------------------------------------------------------------------

    def _say(self, text):
        self.get_logger().info(text)

    def _on_joints(self, msg):
        values = {n: float(v) for n, v in zip(msg.name, msg.position) if n in self.chain.names}
        if not values:
            return
        self.joints = dict(self.joints or {}, **values)
        now = time.monotonic()
        self.joint_history.append((now, dict(self.joints)))
        while self.joint_history and now - self.joint_history[0][0] > 3.0:
            self.joint_history.popleft()

    def _on_image(self, name, msg):
        gray = _gray(msg)
        if gray is None:
            return
        if bool(self.get_parameter("flip_vertical").value):
            gray = np.ascontiguousarray(gray[::-1])
        cam = self.cams[name]
        if cam.K is None or (cam.source or "").startswith("map"):
            cam.on_image_size(gray.shape[1], gray.shape[0])
        found = {tag: corners for tag, corners in self.detector.detect(gray) if tag in self.ids}
        now = time.monotonic()
        buffer = self.frames[name]
        buffer.append((now, found))
        while buffer and now - buffer[0][0] > 3.0:
            buffer.popleft()

    # -- capture loop ------------------------------------------------------------

    def _window(self, name):
        span = float(self.get_parameter("stable_seconds").value)
        now = time.monotonic()
        return [f for t, f in self.frames[name] if now - t <= span]

    def _stable_view(self, name):
        """Averaged corners of tags seen in every frame of the window, if they stayed still."""
        frames = self._window(name)
        if len(frames) < 3:
            return None
        common = set(frames[0])
        for f in frames[1:]:
            common &= set(f)
        limit = float(self.get_parameter("stable_px").value)
        view = {}
        for tag in common:
            stack = np.array([f[tag] for f in frames])
            if np.abs(stack - stack.mean(axis=0)).max() > limit:
                return None  # still moving
            view[tag] = stack.mean(axis=0)
        return view

    def _joints_still(self):
        if self.joints is None:
            return bool(self.get_parameter("assume_zero_joints").value)
        span = float(self.get_parameter("stable_seconds").value)
        now = time.monotonic()
        recent = [j for t, j in self.joint_history if now - t <= span]
        if len(recent) < 2:
            return True
        return all(max(j.get(n, 0.0) for j in recent) - min(j.get(n, 0.0) for j in recent) < 0.003 for n in self.chain.names)

    def _current_joints(self):
        if self.joints is None:
            return {n: 0.0 for n in self.chain.names}
        return {n: float(self.joints.get(n, 0.0)) for n in self.chain.names}

    def _tick(self):
        if self.done:
            return
        if self.joints is None and not bool(self.get_parameter("assume_zero_joints").value):
            self._nag(f"waiting for torso joint states on {self.get_parameter('joint_states_topic').value} "
                      "(EAI bridge running?)")
            return
        if any(c.K is None for c in self.cams.values()):
            self._nag("waiting for images from both cameras")
            return
        front = self._stable_view(dc.FRONT)
        d435 = self._stable_view(dc.D435)
        if front is None or d435 is None or not self._joints_still():
            return
        wall = {t: c for t, c in front.items() if t in self.targets["wall_ids"]}
        if not wall or not d435:
            self._nag("the chassis camera must see a wall tag and the D435 any calibration tag; "
                      f"now front {sorted(front)}, D435 {sorted(d435)}")
            return
        joints = self._current_joints()
        if self.torso_target is not None:
            if any(abs(joints[n] - self.torso_target[n]) > 0.01 for n in self.chain.names):
                return  # still moving to the commanded waist pose
            self._take(front, d435, joints, chassis_only=False, force=True)
            self._next_torso()
            return
        poses = self._wall_poses(wall)
        novel, chassis_moved = self._novel(poses, joints)
        need = int(self.get_parameter("check_captures" if self.mode == "check" else "target_captures").value)
        if self.mode == "check":
            if len(self.session.captures) < need and (novel or len(self.session.captures) >= 1):
                self._take(front, d435, joints, chassis_only=True, force=True)
        elif novel:
            self._take(front, d435, joints, chassis_only=chassis_moved)
            if chassis_moved and self.torso_offsets:
                self.torso_home = joints
                self.torso_plan = list(self.torso_offsets)
                self._next_torso()
        if len(self.session.captures) >= need and self.torso_target is None:
            self.finish()

    def _nag(self, text):
        now = time.monotonic()
        if now - self.last_report > 4.0:
            self.last_report = now
            self._say(text)

    def _wall_poses(self, wall):
        cam = self.cams[dc.FRONT]
        poses = {}
        for tag, corners in wall.items():
            solved = solve_tag(corners, self.session.tag_sizes[tag], cam.K, cam.D)
            if solved is not None:
                poses[tag] = solved[0]
        return poses

    def _novel(self, poses, joints):
        move = float(self.get_parameter("min_move").value)
        turn = math.radians(float(self.get_parameter("min_turn_deg").value))
        jmin = float(self.get_parameter("min_joint_change").value)
        chassis_new = True
        joints_new = True
        for old_poses, old_joints in self.signatures:
            shared = set(old_poses) & set(poses)
            if shared:
                tag = min(shared)
                dist, ang = dc.pose_delta(old_poses[tag], poses[tag])
                same_place = dist < move and ang < turn
            else:
                same_place = False
            same_joints = all(abs(old_joints[n] - joints[n]) < jmin for n in self.chain.names)
            if same_place:
                chassis_new = False
                if same_joints:
                    joints_new = False
        return (chassis_new or joints_new), chassis_new

    def _take(self, front, d435, joints, chassis_only, force=False):
        cams = self.session.cameras
        for name, cam in self.cams.items():
            cams.setdefault(name, {"K": cam.K, "D": cam.D, "source": cam.source})
        obs = [dc.Observation(dc.FRONT, t, c) for t, c in front.items()] + [dc.Observation(dc.D435, t, c) for t, c in d435.items()]
        capture = dc.Capture(joints, obs, stamp=time.time(), label=f"{len(self.session.captures) + 1}")
        self.session.captures.append(capture)
        self.signatures.append((self._wall_poses({t: c for t, c in front.items() if t in self.targets["wall_ids"]}), joints))
        self._save_captures()
        shared = sorted(set(front) & set(d435))
        self._say(
            f"capture {len(self.session.captures)}: front {sorted(front)}, D435 {sorted(d435)}, shared {shared}, "
            f"waist " + ", ".join(f"{n}={joints[n]:+.3f}" for n in self.chain.names)
        )
        if self.mode == "calibrate":
            self._coverage()

    def _save_captures(self):
        if self.captures_file is None:
            return
        data = self.session.to_json()
        for name, cam in self.session.cameras.items():
            data["cameras"][name]["source"] = cam.get("source")
        self.captures_file.parent.mkdir(parents=True, exist_ok=True)
        self.captures_file.write_text(json.dumps(data))

    def _next_torso(self):
        if self.torso_plan:
            offset = self.torso_plan.pop(0)
            self.torso_target = {n: self.torso_home[n] + offset.get(n, 0.0) for n in self.chain.names}
        elif self.torso_home is not None and self.torso_target is not None:
            self.torso_target = None
            target, self.torso_home = self.torso_home, None
            self._command_torso(target)
            self._say("waist back to its pose at this stop; drive to the next stop")
            return
        else:
            self.torso_target = None
            return
        self._command_torso(self.torso_target)

    def _command_torso(self, target):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.chain.names)
        msg.position = [float(target[n]) for n in self.chain.names]
        self.torso_pub.publish(msg)

    def _coverage(self):
        """Which distances, angles and waist poses are still missing."""
        dists, yaws = [], []
        for capture in self.session.captures:
            poses = self._wall_poses({o.tag: o.corners for o in capture.observations if o.camera == dc.FRONT and o.tag in self.targets["wall_ids"]})
            if not poses:
                continue
            T = poses[min(poses)]
            dists.append(float(T[2, 3]) + float(self.base_T_front[0, 3]))
            normal = T[:3, 2]
            yaws.append(math.degrees(math.atan2(normal[0], -normal[2])))
        bins = {"0.9-1.05 m": (0.85, 1.05), "1.05-1.25 m": (1.05, 1.25), "1.25-1.45 m": (1.25, 1.45), "1.45-1.65 m": (1.45, 1.65)}
        missing = [k for k, (a, b) in bins.items() if not any(a <= d < b for d in dists)]
        turned = {"turned left": any(y > 7 for y in yaws), "turned right": any(y < -7 for y in yaws)}
        poses = {tuple(round(c.joints[n], 2) for n in self.chain.names) for c in self.session.captures}
        advice = []
        if missing:
            advice.append("stand at " + ", ".join(missing) + " from the wall")
        advice += [f"stop once {k} ~10-15 deg" for k, ok in turned.items() if not ok]
        if len(poses) < 3:
            advice.append(f"change the waist pose (so far {len(poses)} distinct)")
        need = int(self.get_parameter("target_captures").value)
        self._say(f"  {len(self.session.captures)}/{need} captures. " + ("Next: " + "; ".join(advice) if advice else "Coverage complete: keep varying."))

    # -- solve / check ----------------------------------------------------------

    def finish(self):
        self.done = True
        if self.mode == "check":
            self._check()
        else:
            self.exit_code = 0 if solve_and_save(self.session, self.chain, self.output, self, self._limits()) else 1

    def _limits(self):
        return float(self.get_parameter("max_planar_mm").value), float(self.get_parameter("max_yaw_deg").value), int(self.get_parameter("holdout_every").value)

    def _check(self):
        max_mm, max_yaw, _ = self._limits()
        report = dc.check(self.session, self.chain, self.result, max_planar_mm=max_mm, max_yaw_deg=max_yaw)
        if report["ok"]:
            self._say(f"CHECK PASS: chassis cameras agree within {report['planar_mm']:.1f} mm / {report['yaw_deg']:.2f} deg "
                      f"(limits {max_mm} mm / {max_yaw} deg). Calibration from {self.result.get('created')} is good.")
            self.exit_code = 0
        else:
            reason = report.get("reason") or f"{report['planar_mm']:.1f} mm / {report['yaw_deg']:.2f} deg (limits {max_mm} mm / {max_yaw} deg)"
            self.get_logger().error(
                f"CHECK FAIL: {reason}. Run: tools/calibrate_d435.sh calibrate  "
                "(if the wall/floor sheets were moved, a full calibration re-measures them too)"
            )
            self.exit_code = 1


def solve_and_save(session, chain, output, node=None, limits=(10.0, 0.3, 5)):
    say = (node.get_logger().info if node else print)
    max_mm, max_yaw, holdout = limits
    if len(session.captures) < 6:
        say(f"only {len(session.captures)} captures; need at least 6 (aim for 20+)")
        return False
    try:
        result = dc.calibrate(session, chain, holdout_every=holdout, log=say)
    except ValueError as error:
        say(f"calibration failed: {error}")
        return False
    nominal_note = ""
    v = result["validation"]
    ok = bool(v["captures"]) and v["planar_mm"]["max"] <= max_mm and v["yaw_deg"]["max"] <= max_yaw
    if output is not None:
        if output.exists():
            previous = json.loads(output.read_text())
            moved, turned = dc.pose_delta(np.array(previous["matrix"]), np.array(result["matrix"]))
            nominal_note = f"; vs previous calibration ({previous.get('created')}): {moved * 1000:.1f} mm, {math.degrees(turned):.2f} deg"
            history = output.parent / "history"
            history.mkdir(parents=True, exist_ok=True)
            shutil.copy(output, history / f"d435_calib_{previous.get('created', 'old').replace(' ', '_').replace(':', '')}.json")
        result["intrinsics_source"] = {k: v.get("source") for k, v in session.cameras.items()}
        result["validation_ok"] = ok
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))
    say(
        f"mount {result['parent']} -> {result['child']}: xyz {result['xyz']} m, rpy {result['rpy_deg']} deg{nominal_note}"
    )
    say(f"reprojection rms {result['rms_px']} px; joints covered {result['joint_ranges']}")
    if v["captures"]:
        say(
            f"held-out check on {v['captures']} captures: chassis cameras agree within "
            f"{v['planar_mm']['max']:.1f} mm (median {v['planar_mm']['median']:.1f}), "
            f"{v['yaw_deg']['max']:.2f} deg yaw -> {'PASS' if ok else 'FAIL'} (limits {max_mm} mm / {max_yaw} deg)"
        )
    else:
        say("not enough captures to hold any out: the result is unchecked")
    if output is not None:
        say(f"saved {output}")
    return ok


def main():
    rclpy.init()
    node = D435CalibNode()
    code = 0
    try:
        if node.mode == "solve":
            path = node.captures_file
            if path is None or not path.exists():
                node.get_logger().error(f"captures_file {path} not found")
                code = 2
            else:
                session = dc.Session.from_json(json.loads(path.read_text()))
                code = 0 if solve_and_save(session, node.chain, node.output, node, (
                    float(node.get_parameter("max_planar_mm").value),
                    float(node.get_parameter("max_yaw_deg").value),
                    int(node.get_parameter("holdout_every").value))) else 1
        else:
            while rclpy.ok() and not node.done:
                rclpy.spin_once(node, timeout_sec=0.1)
            code = node.exit_code
    except KeyboardInterrupt:
        if node.mode == "calibrate" and len(node.session.captures) >= int(node.get_parameter("min_captures").value):
            node.get_logger().info("interrupted: solving the captures so far")
            node.finish()
            code = node.exit_code
        else:
            code = 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
