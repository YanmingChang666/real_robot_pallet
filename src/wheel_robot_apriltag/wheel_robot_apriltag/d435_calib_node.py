"""Capture, solve and check the head-D435 mount calibration (see d435_calib.py, calib_layout.py).

The waist does not move: diversity comes from chassis stations only (forward /
back, sideways, turning), facing a wall with 2 wall tags resting on the
baseboard and 2 floor tags butted against it.

Modes (parameter ``mode``)
* ``check``     (daily, ~30 s): park at any station (base_link 1.1-1.5 m from the
  wall, facing it). Two still captures; both cameras must put the chassis in the
  same place with the stored calibration. Exit code 0 = PASS, 1 = FAIL.
* ``calibrate`` (when check fails or the camera was touched, ~5 min): visit the
  stations of calib_targets.json. Manual (default): the node prints how far to
  move/turn to the next station; drive there and stop, capture is automatic once
  the images are still. ``drive:=true``: the node drives the chassis itself on
  ``cmd_topic`` (Twist; Isaac swerve_controller) or, with ``manual_move:=true``, on
  the Linkhou ``/move/ManualMoveCmd`` (TwistStamped, after manual mode + parking off) (slow; closed loop on the chassis camera's wall tags; stops when
  the tags are lost). It solves after ``target_captures`` (default: every station).
  Ctrl-C solves early (at least ``min_captures``).
* ``solve``: re-solve the saved captures file without the robot.
* ``watch``: do not capture or solve. Move the chassis anywhere the tags are
  visible; RViz shows both cameras, the tags, the view cones and the distance
  to each tag. With ``calib/d435_calib.json`` it also prints how far the two
  cameras disagree (the calibration accuracy).

The waist is never commanded. Its joint values are read from ``joint_states_topic``
(or ``fixed_joints``, e.g. ``"0.0,0.0,0.0"`` = lift m, pitch rad, yaw rad) and
stored with each capture; the result holds the mount on waist_yaw_Link and
``base_T_d435`` at that waist pose.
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
from geometry_msgs.msg import Point, TransformStamped, Twist, TwistStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

from wheel_robot_apriltag import calib_layout
from wheel_robot_apriltag import d435_calib as dc
from wheel_robot_apriltag.localize import _gray
from wheel_robot_apriltag.tag_fusion import Detector, camera_in_base, default_intrinsics
import cv2
from wheel_robot_apriltag.urdf_chain import CONFIG_DIR, Chain

TARGETS = CONFIG_DIR / "calib_targets.json"

# View colours: one meaning each, everywhere in the calibration view.
GOOD, WARN, BAD, IDLE = (0.25, 0.85, 0.35), (1.0, 0.65, 0.15), (0.95, 0.25, 0.2), (0.6, 0.6, 0.6)
FRONT_RGB, D435_RGB, NEXT_RGB = (1.0, 0.4, 0.8), (1.0, 0.85, 0.2), (0.3, 0.6, 1.0)
VIEW_GAIN = 20.0  # the two-camera disagreement is drawn this many times larger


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


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _movable_joints(urdf_path):
    """Non-fixed, non-mimic joints of a URDF file ([] if unreadable)."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError):
        return []
    return [
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib.get("type") not in ("fixed", None) and joint.find("mimic") is None
    ]


def _vec(values, digits=3):
    return "(" + ", ".join(f"{float(v):+.{digits}f}" for v in values) + ")"


def describe_move(pose, goal):
    """Operator hint: how to get from ``pose`` to ``goal`` in the chassis' own terms."""
    ex, ey = goal[0] - pose[0], goal[1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    fwd, lat = c * ex + s * ey, -s * ex + c * ey
    turn = math.degrees(_wrap(goal[2] - pose[2]))
    parts = []
    if abs(fwd) >= 0.02:
        parts.append(f"{'forward' if fwd > 0 else 'back'} {abs(fwd) * 100:.0f} cm")
    if abs(lat) >= 0.02:
        parts.append(f"{'left' if lat > 0 else 'right'} {abs(lat) * 100:.0f} cm")
    if abs(turn) >= 1.5:
        parts.append(f"turn {'left' if turn > 0 else 'right'} {abs(turn):.0f} deg")
    return ", ".join(parts) or "hold still here"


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
        if self.source and self.source.startswith("yaml") and (width, height) != (self.width, self.height):
            sx, sy = width / self.width, height / self.height
            self.K = np.diag([sx, sy, 1.0]) @ self.K
            self.width, self.height = width, height
            self.source += f" scaled x({sx:.3f}, {sy:.3f}) to {width}x{height}: lens file is for another resolution"
            return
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
        p("fixed_joints", "")  # "lift,pitch,yaw": use these, ignore joint states
        p("assume_zero_joints", False)  # same as fixed_joints "0,0,0"
        p("flip_vertical", False)
        p("target_captures", 0)  # 0 = one per station
        p("min_captures", 8)
        p("check_captures", 2)
        p("stable_seconds", 1.0)
        p("stable_px", 0.5)
        p("min_move", 0.06)
        p("min_turn_deg", 3.0)
        p("station_tol", 0.06)  # m: a capture this close to a station counts for it
        p("station_tol_deg", 3.0)
        p("drive", False)
        p("cmd_topic", "/cmd_vel")
        p("manual_move", False)  # Linkhou: TwistStamped on /move/ManualMoveCmd
        p("max_speed", 0.10)
        p("max_turn", 0.25)
        p("pos_tol", 0.03)
        p("yaw_tol_deg", 1.5)
        p("lost_seconds", 0.5)
        p("max_planar_mm", 10.0)
        p("max_yaw_deg", 0.3)
        p("holdout_every", 4)
        # Robot model in RViz (tools/calibrate_d435.sh starts robot_state_publisher on
        # /calib_view/joint_states): joint relay, and d435_optical hangs off waist_yaw_Link.
        p("urdf_path", "")
        p("watch_after", False)  # calibrate: after the solve, stay in watch mode with the new result
        p("accuracy_samples", 50)
        p("view_tf_topic", "/calib_view/tf")  # still-chassis agreement samples kept for the statistics
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.mode = str(g("mode"))
        self.targets = json.loads(Path(str(g("targets_path"))).read_text())
        self.wall_ids = set(self.targets["wall_ids"])
        self.floor_ids = set(self.targets["floor_ids"])
        self.ids = self.wall_ids | self.floor_ids
        self.stations = [calib_layout.station_pose(s) for s in self.targets.get("stations", [])]
        self.chain = Chain(str(g("chain_urdf")) or None)
        self.output = Path(str(g("output"))) if str(g("output")) else None
        self.captures_file = Path(str(g("captures_file"))) if str(g("captures_file")) else None
        self.fixed_joints = None
        text = str(g("fixed_joints")).strip()
        if text:
            self.fixed_joints = dict(zip(self.chain.names, (float(v) for v in text.split(","))))
        elif bool(g("assume_zero_joints")):
            self.fixed_joints = {n: 0.0 for n in self.chain.names}
        self.done = False
        self.exit_code = 0
        self.cmd_pub = None
        if self.mode == "solve":
            return
        map_path = str(g("map_path"))
        from wheel_robot_apriltag.tile_map import TileMap

        tile_map = TileMap(map_path or None)
        cameras = tile_map.cameras
        self.half = tile_map.half  # chassis half length / width, for the outlines
        self.base_T_front = camera_in_base(cameras["front_cam"])
        self.cams = {
            dc.FRONT: CameraSource(dc.FRONT, cameras["front_cam"], str(g("front_camera_yaml"))),
            dc.D435: CameraSource(dc.D435, cameras["d435"], str(g("d435_camera_yaml"))),
        }
        self.detector = Detector()
        self.frames = {dc.FRONT: collections.deque(), dc.D435: collections.deque()}
        self.image_topics = {}
        self.image_counts = {dc.FRONT: 0, dc.D435: 0}
        self.started = time.monotonic()
        self.joint_history = collections.deque()
        self.last_joints_at = None  # monotonic time of the last /joint_states
        self.joints = None
        self.session = dc.Session.from_targets(self.targets, {}, self.base_T_front, str(self.chain.path))
        self.capture_poses = []  # live chassis pose of each capture
        self.first_joints = None
        self.last_report = 0.0
        self.result = None
        self.drive = bool(g("drive")) and self.mode == "calibrate"
        self.phase = "slide"
        self.goal_index = None
        self.settle_since = None
        self.mount = None
        self.solved_tags = {}
        self.view_pub = None
        self.model_pub = None
        self.fill_joints = []
        self.samples = collections.deque(maxlen=max(1, int(g("accuracy_samples"))))
        self.sample_kind = None
        self.last_sample = 0.0
        self.header_said = False
        self.final_code = None  # exit code of a calibrate solve, kept through watch_after
        if self.mode == "check":
            if self.output is None or not self.output.exists():
                self.get_logger().error(f"no calibration at {self.output}: run calibrate first")
                self.done, self.exit_code = True, 2
                return
            self.result = json.loads(self.output.read_text())
        elif self.output is not None and self.output.exists() and self.mode in ("watch", "calibrate"):
            self.mount, self.result = dc.load_mount(self.output)
            self.solved_tags = {int(k): np.array(v, float) for k, v in self.result.get("tags", {}).items()}
        # The chassis camera is best-effort. The RealSense D435 is reliable;
        # a best-effort subscription receives one frame and then nothing.
        for name, image_param, info_param in ((dc.FRONT, "front_image", "front_info"), (dc.D435, "d435_image", "d435_info")):
            image_topic = _topic(g(image_param))
            if not image_topic:
                raise RuntimeError(f"{image_param} is empty: both cameras are needed")
            reliability = ReliabilityPolicy.RELIABLE if name == dc.D435 else ReliabilityPolicy.BEST_EFFORT
            sensor = QoSProfile(depth=2, reliability=reliability, history=HistoryPolicy.KEEP_LAST)
            self.create_subscription(Image, image_topic, lambda m, n=name: self._on_image(n, m), sensor)
            self.image_topics[name] = (image_topic, "best effort" if reliability == ReliabilityPolicy.BEST_EFFORT else "reliable")
            info_topic = _topic(g(info_param))
            if info_topic:
                self.create_subscription(CameraInfo, info_topic, self.cams[name].on_info, sensor)
        if self.mode in ("watch", "calibrate"):
            # A private TF tree (calib_view.launch.py remaps RViz and its robot_state_publisher
            # onto it): on /tf, calib -> base_link would be a second parent next to the chassis
            # controller's odom -> base_link, and the main model's arm links would fight this one.
            self.view_tf_pub = self.create_publisher(TFMessage, str(g("view_tf_topic")), 100)
            self.view_pub = self.create_publisher(MarkerArray, "calib/view", 10)
            self.accuracy_pub = self.create_publisher(String, "calib/accuracy", 10)
            urdf = str(g("urdf_path")).strip()
            if urdf:
                self.fill_joints = _movable_joints(urdf)
                self.model_pub = self.create_publisher(JointState, "calib_view/joint_states", 10)
                self._say(f"robot model from {urdf}: d435_optical is drawn on {self.chain.tip} with the calibrated mount")
        if self.fixed_joints is None:
            self.create_subscription(JointState, str(g("joint_states_topic")), self._on_joints, 20)
        self.manual_move = bool(g("manual_move"))
        if self.drive and self.manual_move:
            self.cmd_pub = self.create_publisher(TwistStamped, "/move/ManualMoveCmd", 10)
            self._prepare_manual_move()
        elif self.drive:
            self.cmd_pub = self.create_publisher(Twist, str(g("cmd_topic")), 10)
        self.create_timer(0.1, self._tick)
        bb = self.targets.get("baseboard", {})
        self._say(
            f"mode {self.mode}: wall tags {sorted(self.wall_ids)}, floor tags {sorted(self.floor_ids)} "
            f"(baseboard {bb.get('height', 0) * 1000:.0f} x {bb.get('thickness', 0) * 1000:.0f} mm); waist joints "
            + (f"fixed {self.fixed_joints}" if self.fixed_joints else f"from {g('joint_states_topic')}")
            + f"; result {self.output}"
        )
        if self.mode == "calibrate":
            self._say(
                f"{len(self.stations)} stations, base_link "
                f"{self.targets.get('distance_range', [1.1, 1.5])[0]:.2f}-{self.targets.get('distance_range', [1.1, 1.5])[1]:.2f} m "
                "from the wall facing it. The waist stays where it is. "
                + (f"Driving the chassis on {'/move/ManualMoveCmd' if self.manual_move else g('cmd_topic')} at <= {g('max_speed')} m/s: keep a hand on the e-stop."
                   if self.drive else "Drive to each station and stop ~2 s; capture is automatic.")
            )
        elif self.mode == "watch":
            source = f"using {self.output}" if self.mount is not None else "no calib/d435_calib.json yet: tags and distances only"
            self._say(f"Move freely while both cameras see the tags. RViz fixed frame is calib. {source}")
        else:
            self._say("Park facing the calibration wall, base_link 1.1-1.5 m from it, and hold still.")

    # -- inputs ------------------------------------------------------------------

    def _say(self, text):
        self.get_logger().info(text)

    def _relay_joints(self, names, positions):
        """Joint states for the RViz robot model; joints nobody publishes (wheels) at 0."""
        if self.model_pub is None:
            return
        names, positions = list(names), [float(v) for v in positions]
        if len(positions) != len(names):
            return
        missing = [n for n in self.fill_joints if n not in names]
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = names + missing
        out.position = positions + [0.0] * len(missing)
        self.model_pub.publish(out)

    def _on_joints(self, msg):
        self.last_joints_at = time.monotonic()
        self._relay_joints(msg.name, msg.position)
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
        if cam.K is None or (cam.source or "").startswith(("map", "yaml")):
            cam.on_image_size(gray.shape[1], gray.shape[0])
        found = {tag: corners for tag, corners in self.detector.detect(gray) if tag in self.ids}
        self.image_counts[name] += 1
        now = time.monotonic()
        buffer = self.frames[name]
        buffer.append((now, found))
        while buffer and now - buffer[0][0] > 3.0:
            buffer.popleft()

    # -- capture loop ------------------------------------------------------------

    def _camera_problem(self):
        """Which camera is silent, in words; None when both deliver images."""
        grace = 3.0  # subscriptions and the first frames need a moment
        if time.monotonic() - self.started < grace:
            return None
        problems = []
        for name, label in ((dc.FRONT, "chassis camera"), (dc.D435, "D435")):
            if self.frames[name]:
                continue
            topic, qos = self.image_topics.get(name, ("?", "?"))
            if self.image_counts[name] == 0:
                problems.append(f"NO IMAGES from the {label} on {topic} ({qos}) since start")
            else:
                problems.append(f"the {label} stopped sending images on {topic} ({qos}) after {self.image_counts[name]} frames")
        if not problems:
            return None
        return ("; ".join(problems) + ". Captures need both cameras. Check: ros2 topic hz <topic>, "
                "ros2 topic info -v <topic> (publisher, reliability), and the camera driver.")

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
        if self.fixed_joints is not None:
            return True
        span = float(self.get_parameter("stable_seconds").value)
        now = time.monotonic()
        recent = [j for t, j in self.joint_history if now - t <= span]
        if len(recent) < 2:
            return True
        return all(max(j.get(n, 0.0) for j in recent) - min(j.get(n, 0.0) for j in recent) < 0.003 for n in self.chain.names)

    def _current_joints(self):
        if self.fixed_joints is not None:
            return dict(self.fixed_joints)
        return {n: float(self.joints.get(n, 0.0)) for n in self.chain.names}

    def _live_pose(self):
        """Chassis (x, y, yaw) in the calibration frame from the newest front frame, and its age."""
        buffer = self.frames[dc.FRONT]
        if not buffer:
            return None, math.inf
        stamp, found = buffer[-1]
        wall = {t: c for t, c in found.items() if t in self.wall_ids}
        cam = self.cams[dc.FRONT]
        if not wall or cam.K is None:
            return None, math.inf
        pose = dc.chassis_from_wall(wall, self.session.nominal, self.session.tag_sizes, cam.K, cam.D, self.base_T_front)
        return pose, time.monotonic() - stamp

    def _visited(self):
        tol = float(self.get_parameter("station_tol").value)
        tol_yaw = math.radians(float(self.get_parameter("station_tol_deg").value))
        hit = set()
        for k, s in enumerate(self.stations):
            for p in self.capture_poses:
                if math.hypot(p[0] - s[0], p[1] - s[1]) <= tol and abs(_wrap(p[2] - s[2])) <= tol_yaw:
                    hit.add(k)
        return hit

    def _next_station(self, pose):
        """Nearest station not visited yet (nearest keeps trips short)."""
        left = [k for k in range(len(self.stations)) if k not in self._visited()]
        if not left:
            return None
        return min(left, key=lambda k: math.hypot(self.stations[k][0] - pose[0], self.stations[k][1] - pose[1])
                   + 0.3 * abs(_wrap(self.stations[k][2] - pose[2])))

    def _need(self):
        if self.mode == "check":
            return int(self.get_parameter("check_captures").value)
        need = int(self.get_parameter("target_captures").value)
        return need if need > 0 else max(len(self.stations), int(self.get_parameter("min_captures").value))

    def _tick(self):
        if self.done:
            return
        if self.mode == "watch":
            self._live_view()
            return
        if self.mode == "calibrate":
            self._live_view()
        if self.fixed_joints is None and self.joints is None:
            self._stop()
            self._nag(f"waiting for waist joint states on {self.get_parameter('joint_states_topic').value} "
                      "(tools/w1_joint_bridge.sh running? or set fixed_joints:='lift,pitch,yaw')")
            return
        problem = self._camera_problem()
        if problem or any(c.K is None for c in self.cams.values()):
            self._stop()
            self._nag(problem or "waiting for images from both cameras")
            return
        pose, age = self._live_pose()
        if self.drive:
            if not self._drive(pose, age):
                return  # still on the way to a station
            if self.goal_index is None:  # no station left
                self._say("every station visited")
                self.finish()
                return
        front = self._stable_view(dc.FRONT)
        d435 = self._stable_view(dc.D435)
        if front is None or d435 is None or not self._joints_still():
            return
        wall = {t: c for t, c in front.items() if t in self.wall_ids}
        shared = set(wall) & set(d435)
        floor = set(d435) & self.floor_ids
        if not shared or not floor:
            self._nag("need a wall tag seen by both cameras and a floor tag in the D435; "
                      f"now front {sorted(front)}, D435 {sorted(d435)}. "
                      + ("Too close to the wall? Stand 1.1-1.5 m away." if not floor else "Turn toward the wall tags."))
            return
        if pose is None:
            return
        joints = self._current_joints()
        if self.mode == "check":
            last = self.session.captures[-1].stamp if self.session.captures else 0.0
            if len(self.session.captures) < self._need() and time.time() - last >= float(self.get_parameter("stable_seconds").value):
                self._take(front, d435, joints, pose)
        elif self.drive or self._novel(pose):  # driving: we are on a new station
            self._take(front, d435, joints, pose)
            self.goal_index = None
        elif not self.drive:
            self._guide(pose)
        if len(self.session.captures) >= self._need():
            self.finish()
        elif self.mode == "calibrate" and self.stations and len(self._visited()) == len(self.stations) \
                and len(self.session.captures) >= int(self.get_parameter("min_captures").value):
            self._say("every station captured")
            self.finish()

    def _drive(self, pose, age):
        """Drive toward the next station. True once there and stopped (ready to capture)."""
        if pose is None or age > float(self.get_parameter("lost_seconds").value):
            self._stop()
            self.settle_since = None
            self._nag("chassis camera lost the wall tags: stopped. Put the robot 1.1-1.5 m from the wall, facing it.")
            return False
        lo, hi = self.targets.get("distance_range", [1.1, 1.5])
        if not (lo - 0.25 <= -pose[0] <= hi + 0.35) or abs(pose[1]) > 0.6:
            self._stop()
            self._nag(f"chassis at {-pose[0]:.2f} m from the wall, {pose[1]:+.2f} m sideways: outside the station area; "
                      "place it roughly in front of the tags first")
            return False
        if self.goal_index is None:
            self.goal_index = self._next_station(pose)
            self.phase = "slide"
            if self.goal_index is None:
                self._stop()
                return True
            self._say(f"driving to station {self.goal_index + 1}/{len(self.stations)}: {describe_move(pose, self.stations[self.goal_index])}")
        vx, vy, wz, self.phase = dc.station_twist(
            pose, self.stations[self.goal_index], self.phase,
            max_speed=float(self.get_parameter("max_speed").value),
            max_turn=float(self.get_parameter("max_turn").value),
            pos_tol=float(self.get_parameter("pos_tol").value),
            yaw_tol=math.radians(float(self.get_parameter("yaw_tol_deg").value)))
        if self.phase != "done":
            self.settle_since = None
            self._publish(vx, vy, wz)
            return False
        self._stop()
        now = time.monotonic()
        if self.settle_since is None:
            self.settle_since = now
        # Wait out the stable window after the wheels stop, so the views are of a still chassis.
        return now - self.settle_since >= float(self.get_parameter("stable_seconds").value) + 0.3

    def _publish(self, vx, vy, wz):
        if self.cmd_pub is None:
            return
        if self.manual_move:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = float(vx), float(vy), float(wz)
        else:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
        try:
            self.cmd_pub.publish(msg)
        except Exception as error:  # context already shut down
            self.get_logger().warning(f"could not publish to {self.get_parameter('cmd_topic').value}: {error}")

    def _prepare_manual_move(self):
        """Linkhou Move: manual control mode, parking off (as tile_navigate's manual_move)."""
        from move.srv import SetControlMode, SetParkingMode

        for srv, name, field, value in ((SetControlMode, "/move/SetControlMode", "mode", 1),
                                        (SetParkingMode, "/move/SetParkingMode", "enable", False)):
            client = self.create_client(srv, name)
            if not client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f"{name} is not available: is the Linkhou Move driver running?")
            request = srv.Request()
            setattr(request, field, value)
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
            result = future.result() if future.done() else None
            if result is None:
                raise RuntimeError(f"{name} did not answer")
            self._say(f"{name} -> {field}={value}: code {result.error_code} {result.error_msg}")

    def _stop(self):
        self._publish(0.0, 0.0, 0.0)

    def _tag_pose(self, tag):
        if tag in self.solved_tags:
            return self.solved_tags[tag]
        return self.session.nominal.get(tag)

    def _d435_in_base(self):
        """``(base_T_d435, from_calibration)``. Map pose when no mount or no waist joints."""
        joints = self.fixed_joints if self.fixed_joints is not None else self.joints
        if self.mount is not None and joints is not None:
            return self.chain.transform(self._current_joints()) @ self.mount, True
        return camera_in_base(self.cams[dc.D435].map_camera), False

    def _latest(self, name):
        buffer = self.frames[name]
        return None if not buffer else buffer[-1][1]

    def _range_m(self, corners, size, camera):
        if camera.K is None:
            return None
        distortion = np.zeros(5) if camera.D is None else np.asarray(camera.D, float)
        ok, _rvec, tvec = cv2.solvePnP(
            dc.tag_corners(size).astype(np.float32),
            np.asarray(corners, np.float32).reshape(4, 2),
            np.asarray(camera.K, float),
            distortion,
            flags=cv2.SOLVEPNP_IPPE,
        )
        return None if not ok else float(np.linalg.norm(tvec))

    def _send_tf(self, parent, child, matrix):
        message = TransformStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = parent
        message.child_frame_id = child
        message.transform.translation.x = float(matrix[0, 3])
        message.transform.translation.y = float(matrix[1, 3])
        message.transform.translation.z = float(matrix[2, 3])
        quat = dc.quat_from_matrix(matrix[:3, :3])
        message.transform.rotation.x, message.transform.rotation.y, message.transform.rotation.z, message.transform.rotation.w = (
            float(v) for v in quat
        )
        return message

    def _marker(self, ns, mid, kind, frame="calib"):
        marker = Marker()
        marker.header.frame_id = frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns, marker.id, marker.type, marker.action = ns, mid, kind, Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 0.02
        marker.color.a = 1.0
        return marker

    def _frustum(self, mid, frame, camera_meta, color):
        width = float(camera_meta.get("width", 1280))
        height = float(camera_meta.get("height", 720))
        half_w = math.tan(math.radians(float(camera_meta.get("hfov_deg", 70))) / 2.0)
        vfov = camera_meta.get("vfov_deg")
        half_h = math.tan(math.radians(float(vfov)) / 2.0) if vfov else half_w * height / width
        depth = 0.35
        marker = self._marker("frustum", mid, Marker.LINE_LIST, frame)
        marker.scale.x = 0.006
        marker.color.r, marker.color.g, marker.color.b = color
        corners = [Point(x=sx * half_w * depth, y=sy * half_h * depth, z=depth) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        origin = Point(x=0.0, y=0.0, z=0.0)
        for index, corner in enumerate(corners):
            marker.points += [origin, corner, corner, corners[(index + 1) % 4]]
        return marker

    def _poses_from(self, front, d435, base_T_d435):
        """Chassis ``(x, y, yaw)`` from each camera's wall tags (None where it sees none).

        Wall tags only: chassis_from_wall solves with IPPE, which needs coplanar
        points, and a wall + floor mix (what the D435 sees) makes it fail.
        """
        sizes = self.session.tag_sizes
        front_cam, d435_cam = self.cams[dc.FRONT], self.cams[dc.D435]
        front = {t: c for t, c in front.items() if t in self.wall_ids} if front_cam.K is not None else {}
        d435 = {t: c for t, c in d435.items() if t in self.wall_ids} if d435_cam.K is not None else {}
        front_world = {tag: self._tag_pose(tag) for tag in front if self._tag_pose(tag) is not None}
        d435_world = {tag: self._tag_pose(tag) for tag in d435 if self._tag_pose(tag) is not None}
        pose_front = dc.chassis_from_wall(front, front_world, sizes, front_cam.K, front_cam.D, self.base_T_front)
        pose_d435 = dc.chassis_from_wall(d435, d435_world, sizes, d435_cam.K, d435_cam.D, base_T_d435)
        return pose_front, pose_d435

    @staticmethod
    def _disagreement(pose_front, pose_d435):
        planar_mm = math.hypot(pose_d435[0] - pose_front[0], pose_d435[1] - pose_front[1]) * 1000.0
        return planar_mm, abs(math.degrees(_wrap(pose_d435[2] - pose_front[2])))

    def _still_agreement(self, base_T_d435):
        """Disagreement from the averaged corners of a still window; None while the chassis or waist moves."""
        if not self._joints_still():
            return None
        front, d435 = self._stable_view(dc.FRONT), self._stable_view(dc.D435)
        if not front or not d435:
            return None
        pose_front, pose_d435 = self._poses_from(front, d435, base_T_d435)
        if pose_front is None or pose_d435 is None:
            return None
        return self._disagreement(pose_front, pose_d435)

    def _calibration_lines(self):
        if self.mount is None:
            return ["no calib/d435_calib.json: the D435 sits at the map's nominal pose"]
        r = self.result or {}
        lines = [f"calibration {r.get('created', '?')} ({r.get('model', '')}, {r.get('captures', '?')} captures)"]
        lines.append(f"mount {r.get('parent', self.chain.tip)} -> {r.get('child', 'd435_optical')}: "
                     f"xyz {_vec(r.get('xyz', self.mount[:3, 3]))} m, rpy {_vec(r.get('rpy_deg', dc._rpy(self.mount)), 2)} deg")
        rms = r.get("rms_px") or {}
        rms_text = ", ".join(f"{k} {v:.2f}" for k, v in rms.items() if isinstance(v, (int, float))) or "?"
        v = r.get("validation") or {}
        if v.get("captures") and v.get("planar_mm") and v.get("yaw_deg"):
            lines.append(f"solve: reprojection rms {rms_text} px; held-out {v['captures']} captures "
                         f"max {v['planar_mm']['max']:.1f} mm / {v['yaw_deg']['max']:.2f} deg "
                         f"({'PASS' if r.get('validation_ok') else 'FAIL'})")
        else:
            lines.append(f"solve: reprojection rms {rms_text} px; no held-out check")
        return lines

    def _live_view(self):
        """TF, tag rays, the calibrated transforms and the two-camera agreement. Safe to call every tick."""
        if self.view_pub is None:
            return
        no_joints = self.fixed_joints is None and (
            self.last_joints_at is None or time.monotonic() - self.last_joints_at > 1.0)
        if self.model_pub is not None and self.fixed_joints is not None:
            self._relay_joints(list(self.fixed_joints), list(self.fixed_joints.values()))
        elif self.model_pub is not None and no_joints:
            # Without joint values robot_state_publisher cannot place the waist and arm links,
            # and RViz leaves them at the fixed frame's origin (standing at the wall tags).
            self._relay_joints([], [])
        problem = self._camera_problem()
        if problem:
            self._nag(problem)
        front = self._latest(dc.FRONT) or {}
        d435 = self._latest(dc.D435) or {}
        sizes = self.session.tag_sizes
        front_cam, d435_cam = self.cams[dc.FRONT], self.cams[dc.D435]
        base_T_d435, mounted = self._d435_in_base()
        pose_front, pose_d435 = self._poses_from(front, d435, base_T_d435)
        on_model = self.model_pub is not None and mounted
        transforms = []
        # base_link from the chassis camera (the reference); without its view, from the
        # D435 so the robot model, the D435 and the tags stay in one tree.
        anchor_pose = pose_front if pose_front is not None else pose_d435
        if anchor_pose is not None:
            transforms.append(self._send_tf("calib", "base_link", dc.planar(anchor_pose)))
            transforms.append(self._send_tf("base_link", "camera_front", self.base_T_front))
            if not on_model:
                transforms.append(self._send_tf("base_link", "d435_optical", base_T_d435))
        if on_model:
            # The calibrated relation itself; robot_state_publisher moves waist_yaw_Link with the joints.
            transforms.append(self._send_tf(self.chain.tip, "d435_optical", self.mount))
        if pose_d435 is not None:
            transforms.append(self._send_tf("calib", "base_d435", dc.planar(pose_d435)))
        for tag in self.session.nominal:
            transforms.append(self._send_tf("calib", f"tag_{tag}", self._tag_pose(tag)))
        if transforms:
            self.view_tf_pub.publish(TFMessage(transforms=transforms))

        # -- accuracy samples (unchanged statistics) ----------------------------
        limit_mm = float(self.get_parameter("max_planar_mm").value)
        limit_yaw = float(self.get_parameter("max_yaw_deg").value)
        kind = "calibrated" if mounted else ("map camera (no waist joints yet)" if self.mount is not None else "map nominal pose")
        if kind != self.sample_kind:
            self.samples.clear()
            self.sample_kind = kind
        now = time.monotonic()
        still = self._still_agreement(base_T_d435)
        ok = lambda mm, deg: mm <= limit_mm and deg <= limit_yaw  # noqa: E731
        new_sample = False
        if still is not None and now - self.last_sample >= float(self.get_parameter("stable_seconds").value):
            self.samples.append(still)
            self.last_sample = now
            new_sample = True
        median = worst = None
        if self.samples:
            mm = sorted(s[0] for s in self.samples)
            deg = sorted(s[1] for s in self.samples)
            median, worst = (mm[len(mm) // 2], deg[len(deg) // 2]), (mm[-1], deg[-1])
        moving = None
        if still is None and pose_front is not None and pose_d435 is not None:
            moving = self._disagreement(pose_front, pose_d435)

        # -- status: one headline, one hint ---------------------------------------
        shown = still if still is not None else median
        if problem:
            state, headline = BAD, "NO IMAGES"
            hint = "; ".join(f"{label} silent" for name, label in ((dc.FRONT, "chassis camera"), (dc.D435, "D435"))
                             if not self.frames[name]) + " - see terminal"
        elif pose_front is None and pose_d435 is None:
            state, headline, hint = IDLE, "NO WALL TAGS", "face the wall tags, 1.1-1.5 m away"
        elif pose_front is None or pose_d435 is None:
            who = "chassis camera" if pose_front is None else "D435"
            state, headline, hint = WARN, f"{who.upper()} SEES NO WALL TAG", "turn toward the wall tags"
        elif self.mount is None:
            state, headline = WARN, "NOT CALIBRATED"
            gap = still if still is not None else moving
            hint = ("run: tools/calibrate_d435.sh calibrate" +
                    (f"   (map pose is {gap[0]:.0f} mm / {gap[1]:.1f} deg off)" if gap else ""))
        elif still is not None:
            state = GOOD if ok(*still) else BAD
            headline = f"{'PASS' if ok(*still) else 'OVER'}  {still[0]:.1f} mm  {still[1]:.2f} deg"
            hint = None
        else:
            state, headline = IDLE, "MOVING"
            hint = f"stop {float(self.get_parameter('stable_seconds').value) + 0.5:.0f} s to measure"
        if hint is None:
            hint = (f"{len(self.samples)} stop{'' if len(self.samples) == 1 else 's'}  median {median[0]:.1f} mm {median[1]:.2f} deg  "
                    f"max {worst[0]:.1f} mm {worst[1]:.2f} deg" if median else "measuring...")
        next_station = None
        if self.mode == "calibrate" and self.stations and pose_front is not None:
            next_station = self._next_station(pose_front)
            if next_station is not None and not problem:
                hint = (f"station {len(self._visited()) + 1}/{len(self.stations)}: "
                        f"{describe_move(pose_front, self.stations[next_station])}")
        waist = self._waist_moved()
        if waist:
            hint += f"   waist {waist}"
        if no_joints:
            hint += f"   NO {self.get_parameter('joint_states_topic').value}: waist drawn at 0 (tools/w1_joint_bridge.sh?)"

        # -- markers ----------------------------------------------------------------
        array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        array.markers.append(clear)
        hud_y = 0.0
        array.markers.append(self._text("hud", 0, headline, (0.0, hud_y, 1.12), 0.10, state))
        array.markers.append(self._text("hud", 1, hint, (0.0, hud_y, 1.00), 0.045, (0.92, 0.92, 0.92)))
        for row, (label, value, limit, z) in enumerate((
            ("position", None if shown is None else shown[0], limit_mm, 0.88),
            ("heading", None if shown is None else shown[1], limit_yaw, 0.82),
        )):
            array.markers += self._gauge(row, label, value, limit, z, hud_y)
        array.markers.append(self._frustum(0, "camera_front", front_cam.map_camera, FRONT_RGB))
        array.markers.append(self._frustum(1, "d435_optical", d435_cam.map_camera, D435_RGB))
        # Chassis as each camera places it; the arrow is their disagreement x VIEW_GAIN.
        if pose_front is not None:
            array.markers.append(self._footprint(0, pose_front, (0.95, 0.95, 0.95)))
        if pose_d435 is not None:
            array.markers.append(self._footprint(1, pose_d435, D435_RGB))
        if pose_front is not None and pose_d435 is not None:
            array.markers += self._error_glyph(pose_front, pose_d435, state)
        for tag in self.session.nominal:
            pose = self._tag_pose(tag)
            both, either = tag in front and tag in d435, tag in front or tag in d435
            color, alpha = (GOOD, 0.9) if both else ((WARN, 0.9) if either else (IDLE, 0.35))
            cube = self._marker("tags", int(tag), Marker.CUBE)
            cube.pose.position.x, cube.pose.position.y, cube.pose.position.z = (float(v) for v in pose[:3, 3])
            quat = dc.quat_from_matrix(pose[:3, :3])
            cube.pose.orientation.x, cube.pose.orientation.y, cube.pose.orientation.z, cube.pose.orientation.w = (float(v) for v in quat)
            cube.scale.x = cube.scale.y = float(sizes[tag])
            cube.scale.z = 0.004
            cube.color.r, cube.color.g, cube.color.b = color
            cube.color.a = alpha
            array.markers.append(cube)
            above = pose[:3, 3] + np.array([0.0, 0.0, float(sizes[tag]) * 0.6 + 0.03])
            array.markers.append(self._text("tag_ids", int(tag), str(tag), above, 0.035, (0.85, 0.85, 0.85)))
        for name, found, rgb, origin, extrinsics, offset in (
            ("front", front, FRONT_RGB, pose_front, self.base_T_front, 0),
            ("D435", d435, D435_RGB, pose_d435, base_T_d435, 100),
        ):
            if origin is None:
                continue
            camera_xyz = (dc.planar(origin) @ extrinsics)[:3, 3]
            for index, tag in enumerate(sorted(found)):
                pose = self._tag_pose(tag)
                if pose is None:
                    continue
                ray = self._marker("rays", offset + index, Marker.LINE_LIST)
                ray.scale.x = 0.004
                ray.color.r, ray.color.g, ray.color.b = rgb
                ray.color.a = 0.7
                ray.points = [Point(x=float(camera_xyz[0]), y=float(camera_xyz[1]), z=float(camera_xyz[2])),
                              Point(x=float(pose[0, 3]), y=float(pose[1, 3]), z=float(pose[2, 3]))]
                array.markers.append(ray)
        if self.mode == "calibrate" and self.stations:
            array.markers += self._station_markers(next_station)
        self.view_pub.publish(array)

        # -- text for scripts and the terminal ------------------------------------
        rpy = dc._rpy(base_T_d435)
        ranges = []
        for name, found, camera in (("front", front, front_cam), ("D435", d435, d435_cam)):
            bits = [f"{tag} {d:.2f} m" for tag in sorted(found)
                    if (d := self._range_m(found[tag], sizes.get(tag, 0.16), camera)) is not None]
            ranges.append(name + " " + (", ".join(bits) if bits else "no tags"))
        detail = self._calibration_lines() + [
            f"base_link -> d435_optical now ({kind}): xyz {_vec(base_T_d435[:3, 3])} m, rpy {_vec(rpy, 2)} deg",
            headline, hint, " | ".join(ranges)]
        if moving is not None:
            detail.append(f"moving (single frames): {moving[0]:.0f} mm / {moving[1]:.1f} deg")
        self.accuracy_pub.publish(String(data=" | ".join(detail)))
        if not self.header_said:
            self.header_said = True
            for line in self._calibration_lines():
                self._say(line)
            self._say("RViz: big line = accuracy at the last stop (green PASS / red OVER, limit "
                      f"{limit_mm:.0f} mm / {limit_yaw:.1f} deg); bars fill to the white tick at the limit; "
                      f"white outline = chassis by the chassis camera, yellow = by the D435, arrow = their "
                      f"difference x{VIEW_GAIN:.0f}; tags green = both cameras see it, orange = one.")
        if new_sample:
            self._say(f"stop {len(self.samples)}: {still[0]:.1f} mm / {still[1]:.2f} deg "
                      f"-> {'PASS' if ok(*still) else 'OVER LIMIT'}; median {median[0]:.1f} mm / {median[1]:.2f} deg, "
                      f"max {worst[0]:.1f} mm / {worst[1]:.2f} deg ({ranges[0]}; {ranges[1]})")

    # -- view helpers ---------------------------------------------------------------

    def _waist_moved(self):
        """Short note of waist joints away from the calibration pose, or None."""
        if self.mount is None or not self.result or (self.fixed_joints is None and self.joints is None):
            return None
        now = self._current_joints()
        moved = []
        for name, value in (self.result.get("waist_joints") or {}).items():
            delta = now.get(name, 0.0) - float(value)
            prismatic = any(n == name and kind == "prismatic" for n, kind, _, _ in self.chain.joints)
            short = name.replace("_Link", "").replace("waist_", "")
            if prismatic and abs(delta) > 0.005:
                moved.append(f"{short} {delta * 1000:+.0f} mm")
            elif not prismatic and abs(delta) > math.radians(0.5):
                moved.append(f"{short} {math.degrees(delta):+.1f} deg")
        return ", ".join(moved) or None

    def _text(self, ns, mid, text, xyz, height, rgb):
        marker = self._marker(ns, mid, Marker.TEXT_VIEW_FACING)
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = (float(v) for v in xyz)
        marker.scale.z = height
        marker.color.r, marker.color.g, marker.color.b = rgb
        marker.text = text
        return marker

    def _gauge(self, row, label, value, limit, z, y0):
        """Bar along the wall: empty = 0, white tick = the limit, full = twice the limit."""
        length, half = 0.8, 0.4
        out = []
        back = self._marker("gauge", row * 10, Marker.CUBE)
        back.pose.position.x, back.pose.position.y, back.pose.position.z = -0.005, y0, z
        back.scale.x, back.scale.y, back.scale.z = 0.004, length, 0.035
        back.color.r = back.color.g = back.color.b = 0.25
        out.append(back)
        tick = self._marker("gauge", row * 10 + 1, Marker.CUBE)
        tick.pose.position.x, tick.pose.position.y, tick.pose.position.z = -0.012, y0, z
        tick.scale.x, tick.scale.y, tick.scale.z = 0.004, 0.006, 0.05
        tick.color.r = tick.color.g = tick.color.b = 1.0
        out.append(tick)
        if value is not None:
            filled = length * min(1.0, value / (2.0 * limit)) if limit > 0 else length
            bar = self._marker("gauge", row * 10 + 2, Marker.CUBE)
            # +y is left as seen from the robot: the bar grows from the left end.
            bar.pose.position.x, bar.pose.position.y, bar.pose.position.z = -0.009, y0 + half - filled / 2.0, z
            bar.scale.x, bar.scale.y, bar.scale.z = 0.004, max(filled, 0.004), 0.035
            bar.color.r, bar.color.g, bar.color.b = GOOD if value <= limit else BAD
            out.append(bar)
        out.append(self._text("gauge", row * 10 + 3, label, (0.0, y0 + half + 0.13, z), 0.035, (0.8, 0.8, 0.8)))
        return out

    def _footprint(self, mid, pose, rgb):
        """Chassis outline on the floor, with a nose line showing its heading."""
        hx, hy = self.half
        corners = [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy), (hx, hy), (hx + 0.12, 0.0), (hx, -hy)]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        marker = self._marker("chassis", mid, Marker.LINE_STRIP)
        marker.scale.x = 0.01
        marker.color.r, marker.color.g, marker.color.b = rgb
        marker.points = [Point(x=float(pose[0] + c * x - s * y), y=float(pose[1] + s * x + c * y), z=0.01 + 0.005 * mid)
                         for x, y in corners]
        return marker

    def _error_glyph(self, pose_front, pose_d435, rgb):
        """Arrow from the chassis camera's chassis centre toward the D435's, magnified, plus the yaw gap.

        Millimetres are drawn VIEW_GAIN times larger; a gap that would come out longer than
        0.6 m (an uncalibrated D435 is decimetres off) is drawn smaller, down to true size.
        """
        gap = math.hypot(pose_d435[0] - pose_front[0], pose_d435[1] - pose_front[1])
        gain = VIEW_GAIN if gap * VIEW_GAIN <= 0.6 else max(1.0, 0.6 / max(gap, 1e-9))
        dx, dy = (pose_d435[0] - pose_front[0]) * gain, (pose_d435[1] - pose_front[1]) * gain
        dyaw = _wrap(pose_d435[2] - pose_front[2]) * gain
        out = []
        arrow = self._marker("error", 0, Marker.ARROW)
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.02, 0.045, 0.06
        arrow.color.r, arrow.color.g, arrow.color.b = rgb
        start = Point(x=float(pose_front[0]), y=float(pose_front[1]), z=0.03)
        arrow.points = [start, Point(x=float(pose_front[0] + dx), y=float(pose_front[1] + dy), z=0.03)]
        out.append(arrow)
        fan = self._marker("error", 1, Marker.LINE_LIST)
        fan.scale.x = 0.008
        fan.color.r, fan.color.g, fan.color.b = rgb
        reach = 0.6
        for yaw in (pose_front[2], pose_front[2] + dyaw):
            fan.points += [start, Point(x=float(pose_front[0] + reach * math.cos(yaw)),
                                        y=float(pose_front[1] + reach * math.sin(yaw)), z=0.03)]
        out.append(fan)
        out.append(self._text("error", 2, f"x{gain:.0f}" if gain > 1.05 else "true size", (pose_front[0] + dx, pose_front[1] + dy, 0.12), 0.04, rgb))
        return out

    def _station_markers(self, next_station):
        out = []
        done = self._visited()
        for k, (x, y, yaw) in enumerate(self.stations):
            if k in done:
                rgb, alpha = GOOD, 0.8
            elif k == next_station:
                rgb, alpha = NEXT_RGB, 0.9
            else:
                rgb, alpha = IDLE, 0.4
            disc = self._marker("stations", k, Marker.CYLINDER)
            disc.pose.position.x, disc.pose.position.y, disc.pose.position.z = float(x), float(y), 0.003
            disc.scale.x = disc.scale.y = 0.10 if k == next_station else 0.07
            disc.scale.z = 0.004
            disc.color.r, disc.color.g, disc.color.b = rgb
            disc.color.a = alpha
            out.append(disc)
            nose = self._marker("stations", 100 + k, Marker.ARROW)
            nose.scale.x, nose.scale.y, nose.scale.z = 0.008, 0.02, 0.03
            nose.color.r, nose.color.g, nose.color.b = rgb
            nose.color.a = alpha
            nose.points = [Point(x=float(x), y=float(y), z=0.006),
                           Point(x=float(x + 0.12 * math.cos(yaw)), y=float(y + 0.12 * math.sin(yaw)), z=0.006)]
            out.append(nose)
        if next_station is not None:
            x, y, _ = self.stations[next_station]
            out.append(self._text("stations", 999, f"next {next_station + 1}", (x, y, 0.12), 0.05, NEXT_RGB))
        return out

    def _guide(self, pose):
        k = self._next_station(pose)
        if k is not None:
            self._nag(f"next: station {k + 1}/{len(self.stations)}: {describe_move(pose, self.stations[k])}")

    def _nag(self, text):
        now = time.monotonic()
        if now - self.last_report > 4.0:
            self.last_report = now
            self._say(text)

    def _novel(self, pose):
        move = float(self.get_parameter("min_move").value)
        turn = math.radians(float(self.get_parameter("min_turn_deg").value))
        return all(math.hypot(p[0] - pose[0], p[1] - pose[1]) >= move or abs(_wrap(p[2] - pose[2])) >= turn
                   for p in self.capture_poses)

    def _take(self, front, d435, joints, pose):
        cams = self.session.cameras
        for name, cam in self.cams.items():
            cams.setdefault(name, {"K": cam.K, "D": cam.D, "source": cam.source})
        obs = [dc.Observation(dc.FRONT, t, c) for t, c in front.items()] + [dc.Observation(dc.D435, t, c) for t, c in d435.items()]
        label = f"{len(self.session.captures) + 1} at ({-pose[0]:.2f} m, {pose[1]:+.2f} m, {math.degrees(pose[2]):+.1f} deg)"
        self.session.captures.append(dc.Capture(joints, obs, stamp=time.time(), label=label))
        self.capture_poses.append(tuple(float(v) for v in pose))
        if self.first_joints is None:
            self.first_joints = joints
        elif any(abs(joints[n] - self.first_joints[n]) > 0.01 for n in self.chain.names):
            self.get_logger().warning("the waist moved since the first capture: keep it still for the whole calibration")
        self._save_captures()
        self._say(
            f"capture {label}: front {sorted(front)}, D435 {sorted(d435)}; "
            + (f"stations done {len(self._visited())}/{len(self.stations)}" if self.mode == "calibrate" else "")
        )

    def _save_captures(self):
        if self.captures_file is None:
            return
        data = self.session.to_json()
        for name, cam in self.session.cameras.items():
            data["cameras"][name]["source"] = cam.get("source")
        self.captures_file.parent.mkdir(parents=True, exist_ok=True)
        self.captures_file.write_text(json.dumps(data))

    # -- solve / check ----------------------------------------------------------

    def finish(self):
        self._stop()
        self.done = True
        if self.mode == "check":
            self._check()
            return
        before = self.output.stat().st_mtime_ns if self.output is not None and self.output.exists() else None
        self.exit_code = 0 if solve_and_save(self.session, self.chain, self.output, self, self._limits()) else 1
        written = self.output is not None and self.output.exists() and self.output.stat().st_mtime_ns != before
        if self.mode == "calibrate" and bool(self.get_parameter("watch_after").value) and written:
            self._enter_watch()

    def _enter_watch(self):
        """Show the result just solved: same view, new mount, fresh accuracy statistics."""
        self.final_code = self.exit_code
        self.mode = "watch"
        self.drive = False
        self.mount, self.result = dc.load_mount(self.output)
        self.solved_tags = {int(k): np.array(v, float) for k, v in self.result.get("tags", {}).items()}
        self.samples.clear()
        self.sample_kind = None
        self.header_said = False
        self.done = False
        self._say(
            "now watching the new calibration: stop facing the wall at a few places to collect still "
            "accuracy samples. Ctrl-C to exit (exit code is the solve's: "
            f"{'PASS' if self.final_code == 0 else 'FAIL'})."
        )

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


def solve_and_save(session, chain, output, node=None, limits=(10.0, 0.3, 4)):
    say = (node.get_logger().info if node else print)
    max_mm, max_yaw, holdout = limits
    if len(session.captures) < 6:
        say(f"only {len(session.captures)} captures; need at least 6 (aim for every station)")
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
    say(f"mount {result['parent']} -> {result['child']}: xyz {result['xyz']} m, rpy {result['rpy_deg']} deg{nominal_note}")
    say(f"base_link -> d435 at waist {result['waist_joints']}: xyz {result['base_T_d435_xyz']} m, "
        f"rpy {result['base_T_d435_rpy_deg']} deg; chassis on the floor {result['chassis_on_floor']}")
    say(f"reprojection rms {result['rms_px']} px; stations covered {result['coverage']}")
    if result["waist_fixed"]:
        say("waist was fixed: exact at this waist pose; other waist poses rely on the URDF torso chain")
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


def _spin(node):
    """Run until done. Ctrl-C in calibrate solves early (and may go on to watch); in watch it exits."""
    while True:
        try:
            while rclpy.ok() and not node.done:
                rclpy.spin_once(node, timeout_sec=0.05)
            return node.exit_code
        except KeyboardInterrupt:
            node._stop()
            if node.mode == "calibrate" and len(node.session.captures) >= int(node.get_parameter("min_captures").value):
                node.get_logger().info("interrupted: solving the captures so far")
                node.done = False
                node.finish()
                if node.mode == "watch":
                    continue  # watch_after: keep showing the new result until the next Ctrl-C
                return node.exit_code
            return node.final_code if node.final_code is not None else 130


def main():
    try:  # keep the context alive on Ctrl-C, so the last zero twist still goes out
        from rclpy.signals import SignalHandlerOptions

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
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
            code = _spin(node)
    except KeyboardInterrupt:
        code = 130
    finally:
        if node.cmd_pub is not None and rclpy.ok():
            node._stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
