"""Chassis pose on the tile floor: wheel odometry corrected by the printed AprilTags.

Inputs
* ``/odom`` (``wheel_odometry`` or the chassis ``/controller/odom``): smooth,
  fast, drifts with distance. The Linkhou controller integrates x, y in its
  ``odom`` frame with its wheel heading, but leaves the message yaw at 0;
  that heading is only in its TF ``odom`` -> ``base_link``.
  ``odom_yaw_from_tf`` takes the yaw from that TF. Rotating x, y by a fixed
  angle instead only matched one start heading (the old ``odom_axis_deg``
  -90 fitted a +90 deg heading and sent the filter sideways at any other).
* Head D435 and chassis ``front_cam`` images: floor tags (IDs 100..) give
  the chassis pose, pallet tags (300..) give the pallet pose.

Outputs
* ``/apriltag/odom`` (``world`` -> ``base_link``) at the odometry rate, with
  the filter's covariance. It jumps by a few mm at each accepted tag fix.
* ``/apriltag/odom_smooth``: the same fused pose with each tag correction
  fed in at a bounded rate (``smooth_rate_cm_s``, ``smooth_rate_deg_s``) on
  top of the wheel odometry, so it has no jumps. The navigator drives its
  travel legs on it and the final fine positioning on ``/apriltag/odom``.
* TF ``world`` -> ``odom`` (the correction), and with ``publish_odom_tf``
  also ``odom`` -> ``base_link`` (else ``wheel_odometry`` publishes it).
* TF ``world`` -> ``pallet``: the pallet centre on the floor, yaw along the
  pallet's +X edge. The map's pose until a pallet tag is measured, then the
  measured one. Arm targets given in ``pallet`` follow the real pallet.
* Transforms are stamped with this node's clock (``tf_stamp: now``), like
  ``ground_truth_tf.py`` and MoveIt's ``/joint_states``, so the base chain
  and the arm links share one time base. ``message`` keeps Isaac's stamps.
* ``/apriltag/tag_fix``: each accepted image's tag-only chassis pose.
* ``/apriltag/status``: one JSON line per processed image (tags seen, used,
  rejected and why, filter sigma).
* ``/apriltag/pallet``: measured pallet centre and yaw.
* With ``d435_calib`` (tools/calibrate_d435.sh): the head D435 sits at
  ``torso_chain(joints) @ mount`` on ``base_link`` for every image, so waist
  motion is followed; TF ``base_link`` -> ``d435_optical`` shows it. Without
  it, the D435 pose is the tag map's fixed one (waist at zero).
  The joints are interpolated at the image stamp (``JointBuffer``). A D435
  image is used for the chassis pose and the pallet only when the torso was
  still for ``d435_still_window`` s before it (within ``d435_still_deg`` /
  ``d435_still_mm``); otherwise its tags are reported as "torso moving" and
  the chassis camera and wheel odometry carry the pose.
* ``/apriltag/pallet_waist`` (with ``d435_calib``): the pallet centre in
  ``waist_yaw_Link``, from a still-torso D435 image, as ``mount @ camera_T_tag``.
  The arms are mounted on that link too, so this pose involves neither the
  torso joints nor the chassis localization: use it for pick / place targets,
  valid for the torso pose at the image stamp.
* ``front_camera_yaml`` / ``d435_camera_yaml``: lens calibration (ROS
  camera_calibration ost.yaml) used instead of CameraInfo / the map default.
* ``/apriltag/seen`` (``MarkerArray``): for each processed image, a line from
  the camera to every tag it read, labelled with ID and distance. Green: used
  for the pose. Orange: refused (reason in ``/apriltag/status``). Blue: pallet
  tag. Grey: before the first fix. Each lasts ``seen_lifetime`` seconds.

No ground truth is read. ``localization_eval`` compares against it separately.
"""

import json
import math
import threading
import time
import traceback

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from wheel_robot_apriltag.joint_buffer import JointBuffer
from wheel_robot_apriltag.localize import _gray
from wheel_robot_apriltag.tag_fusion import (
    Detector,
    OdomBuffer,
    OdomCorrection,
    camera_in_base,
    compose,
    consistent,
    inverse,
    default_intrinsics,
    measure_floor,
    measurement_noise,
    refine_planar,
    solve_tag,
    tag_in_world,
    wrap,
)
from wheel_robot_apriltag.smooth_drive import CorrectionBlender
from wheel_robot_apriltag.tile_map import TileMap


def _stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _rotate_xy(x, y, yaw):
    """Rotate a planar vector by ``yaw`` radians, from reported axes into base_link."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def _planar_matrix(pose, z=0.0):
    x, y, yaw = pose
    m = np.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = math.cos(yaw), -math.sin(yaw), math.sin(yaw), math.cos(yaw)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


class TileLocalize(Node):
    def __init__(self):
        super().__init__("apriltag_tile_localize")
        self.declare_parameter("map_path", "")
        self.declare_parameter("odom_topic", "/controller/odom")
        # Fixed rotation of the odom x, y and twist; 0 for every known source.
        self.declare_parameter("odom_axis_deg", 0.0)
        # Linkhou /controller/odom: yaw stays 0 while x, y follow the wheel
        # heading, which only the chassis TF odom -> base_link carries. The
        # twist is already in base_link. Off for the simulator.
        self.declare_parameter("odom_yaw_from_tf", False)
        # Linkhou real names; empty string skips that camera / CameraInfo subscription.
        self.declare_parameter("front_image", "/driver/camera/camera_front/image/Data")
        self.declare_parameter("front_info", "")
        self.declare_parameter("d435_image", "")
        self.declare_parameter("d435_info", "")
        # Isaac 6.2's camera helper publishes upright images (checked on the 1x1
        # scene: tags decode only unflipped), like a real driver. Kept for setups
        # whose images arrive upside down.
        self.declare_parameter("flip_vertical", False)
        self.declare_parameter("max_tag_distance", 2.6)
        self.declare_parameter("max_reprojection_px", 2.0)
        # One (x, y, yaw) fitted to every corner of the frame's tags, camera tilt from
        # the mount, instead of a median of per-tag 6-DoF solves (tag_fusion.refine_planar).
        self.declare_parameter("joint_tag_fit", True)
        # Camera roll / pitch on top of the mount, estimated in the joint fit whenever
        # 2+ tags are in view and smoothed between frames: the chassis leans a few
        # tenths of a degree differently at each spot of the floor (tag_fusion.refine_planar).
        self.declare_parameter("fit_camera_tilt", True)
        self.declare_parameter("tilt_cameras", "d435")  # comma-separated camera names
        self.declare_parameter("tilt_sigma_deg", 0.5)  # pull towards the running estimate, per frame
        self.declare_parameter("tilt_smoothing", 0.3)  # weight of a new frame in the running estimate
        self.declare_parameter("tilt_max_deg", 2.0)  # a fit beyond this is not trusted (bad tag, wrong mount)
        self.declare_parameter("max_rate", 10.0)  # images per second per camera
        # "tags": start from the first good tag view; or a stop name / "x,y,yaw_deg".
        self.declare_parameter("init", "tags")
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("publish_odom_tf", False)
        self.declare_parameter("tf_stamp", "now")  # "now" or "message"
        self.declare_parameter("pallet_frame", "pallet")
        # base_link above the floor: wheel radius 0.070 m, axle 0.030 m above
        # base_link (URDF wheel_turn z 0.168, wheel_run z -0.138). Isaac's
        # ground truth agrees (0.040). world -> odom carries it, so the arm and
        # tool frames sit at their real height in RViz and MoveIt.
        self.declare_parameter("base_height", 0.040)
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("seen_lifetime", 0.6)
        self.declare_parameter("d435_calib", "")
        self.declare_parameter("joint_states_topic", "/joint_states")
        # D435 images count only when the torso was still this long before them.
        self.declare_parameter("d435_still_window", 0.3)
        self.declare_parameter("d435_still_deg", 0.3)  # waist pitch / yaw change allowed in the window
        self.declare_parameter("d435_still_mm", 3.0)  # lift change allowed in the window
        # How far an image stamp may lie past the newest joint state (HTTP polling lag).
        self.declare_parameter("joint_slack", 0.25)
        self.declare_parameter("front_camera_yaml", "")
        self.declare_parameter("d435_camera_yaml", "")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        # /apriltag/odom_smooth: how fast a tag correction may move the pose (on
        # top of the wheel motion), its time constant, and the gap beyond which
        # it jumps instead (re-localization).
        self.declare_parameter("smooth_rate_cm_s", 2.0)
        self.declare_parameter("smooth_rate_deg_s", 1.0)
        self.declare_parameter("smooth_tau", 0.3)
        self.declare_parameter("smooth_snap_cm", 20.0)
        self.declare_parameter("smooth_snap_deg", 8.0)

        path = str(self.get_parameter("map_path").value) or None
        self.map = TileMap(path)
        self.tags = self.map.tags
        self.views = {}
        for name in ("d435", "front_cam"):
            camera = self.map.cameras[name]
            self.views[name] = {
                "base_T_camera": camera_in_base(camera),
                "K": default_intrinsics(camera),
                "D": None,
                "last": 0.0,
                "from_info": False,
                "size": None,
                "map_camera": camera,
            }
        self.detector = Detector()
        # Detection stays off the executor. A wedged detect() used to freeze
        # this node: no /apriltag/status, no /apriltag/odom, and no world -> odom.
        self._detect_lock = threading.Lock()
        self._worker = None
        self._worker_started = 0.0
        self._pending = None
        for name, param in (("front_cam", "front_camera_yaml"), ("d435", "d435_camera_yaml")):
            path = str(self.get_parameter(param).value).strip()
            if path:
                from wheel_robot_apriltag.d435_calib_node import load_camera_yaml

                K, D, width, height = load_camera_yaml(path)
                self.views[name].update({"K": K, "D": D, "from_yaml": True, "from_info": True, "size": (width, height),
                                         "yaml_K": K, "yaml_size": (width, height)})
                self.get_logger().info(f"{name}: lens calibration from {path} ({width}x{height})")
        self.mount = None
        self.joints = JointBuffer(seconds=3.0)
        calib = str(self.get_parameter("d435_calib").value).strip()
        if calib:
            from sensor_msgs.msg import JointState

            from wheel_robot_apriltag.d435_calib import load_mount
            from wheel_robot_apriltag.urdf_chain import Chain

            self.mount, info = load_mount(calib)
            self.chain = Chain()
            still_rad = math.radians(float(self.get_parameter("d435_still_deg").value))
            still_m = float(self.get_parameter("d435_still_mm").value) / 1000.0
            self.still_tolerances = {
                name: (still_m if kind == "prismatic" else still_rad)
                for name, kind, _, _ in self.chain.joints
                if kind != "fixed"
            }
            self.prismatic = {name for name, kind, _, _ in self.chain.joints if kind == "prismatic"}
            self.create_subscription(
                JointState, str(self.get_parameter("joint_states_topic").value), self._on_joints, 20
            )
            self.get_logger().info(
                f"d435 mount from {calib} ({info.get('created')}): {info['parent']} -> {info['child']} "
                f"xyz {info['xyz']}; following joints {self.chain.names}"
            )
        self.filter = OdomCorrection()
        self.camera_tilt = {}  # camera name -> (roll, pitch) rad on top of its mount, from the tags
        self.buffer = OdomBuffer(seconds=3.0)
        self.last_odom = None  # (stamp msg, pose, twist)
        self.prev_odom_pose = None
        self.fix_count = 0
        self.pallet_pose = (0.0, 0.0, 0.0)  # the map's pallet: centre on the origin
        self.pallet_measured = False
        self.init_text = str(self.get_parameter("init").value).strip()

        self.odom_pub = self.create_publisher(Odometry, "apriltag/odom", 10)
        self.smooth_pub = self.create_publisher(Odometry, "apriltag/odom_smooth", 10)
        self.blender = CorrectionBlender(
            rate_xy=float(self.get_parameter("smooth_rate_cm_s").value) / 100.0,
            rate_yaw=math.radians(float(self.get_parameter("smooth_rate_deg_s").value)),
            tau=float(self.get_parameter("smooth_tau").value),
            snap_xy=float(self.get_parameter("smooth_snap_cm").value) / 100.0,
            snap_yaw=math.radians(float(self.get_parameter("smooth_snap_deg").value)),
        )
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped, "apriltag/tag_fix", 10)
        self.status_pub = self.create_publisher(String, "apriltag/status", 10)
        self.pallet_pub = self.create_publisher(PoseStamped, "apriltag/pallet", 10)
        self.pallet_waist_pub = self.create_publisher(PoseStamped, "apriltag/pallet_waist", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "apriltag/tags", 10)
        self.seen_pub = self.create_publisher(MarkerArray, "apriltag/seen", 10)
        self.tf = TransformBroadcaster(self)
        # Chassis TF odom -> base_link. The Linkhou controller's yaw here is not
        # the yaw in /controller/odom; the filter follows the message, and the
        # model follows this TF, so world -> odom has to be rebuilt from it.
        self._tf_base = None
        self._tf_yaw_noted = False
        self._tf_yaw_waiting = False
        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self._on_odom, 50)
        def _topic_or_none(raw: str) -> str:
            # ros2 launch rejects bare `name:=`; scripts pass none/-/off to disable.
            t = str(raw).strip()
            if t.lower() in ("", "none", "null", "off", "disabled", "-"):
                return ""
            return t

        for name, image_param, info_param in (("d435", "d435_image", "d435_info"), ("front_cam", "front_image", "front_info")):
            image_topic = _topic_or_none(self.get_parameter(image_param).value)
            info_topic = _topic_or_none(self.get_parameter(info_param).value)
            if not image_topic:
                self.get_logger().info(f"{name}: image topic empty, subscription skipped")
                continue
            # RealSense publishes reliable images; a best-effort subscriber is handed a
            # frame and then nothing. The Linkhou chassis camera publishes best effort,
            # and a reliable subscriber never matches it: no chassis-camera fix at all
            # (bags/nav_20261214_032528: 892 frames recorded, 0 processed).
            reliability = ReliabilityPolicy.RELIABLE if name == "d435" else ReliabilityPolicy.BEST_EFFORT
            image_qos = QoSProfile(depth=5, reliability=reliability, history=HistoryPolicy.KEEP_LAST)
            self.create_subscription(Image, image_topic, lambda m, n=name: self._on_image(n, m), image_qos)
            if info_topic:
                self.create_subscription(
                    CameraInfo, info_topic, lambda m, n=name: self._on_info(n, m), image_qos
                )
            else:
                self.get_logger().warn(
                    f"{name}: no CameraInfo ({info_param} empty); using map default K, "
                    "scaled to the first image size"
                )
        self.create_timer(2.0, self._publish_markers)
        self.create_timer(2.0, self._check_publishers)
        self.create_timer(0.05, self._take_detection)
        self.create_timer(0.5, self._watch_detector)
        axis = float(self.get_parameter("odom_axis_deg").value)
        self.get_logger().info(
            f"tag map {self.map.path.name}: {sum(1 for t in self.tags.values() if t['kind'] != 'pallet')} floor tags, "
            f"{sum(1 for t in self.tags.values() if t['kind'] == 'pallet')} pallet tags; init={self.init_text}; "
            f"odom_axis_deg={axis:.1f}"
        )

    def _check_publishers(self):
        """Two odometry sources interleave two origins in the buffer and wreck the fix."""
        odom_topic = str(self.get_parameter("odom_topic").value)
        sources = self.count_publishers(odom_topic)
        if sources > 1:
            self.get_logger().error(
                f"{sources} publishers on {odom_topic}: another wheel_odometry is running "
                "(a second tile_nav launch?). Stop it; localization is unreliable until then.",
                throttle_duration_sec=5.0,
            )
        others = self.count_publishers("apriltag/odom") - 1
        if others > 0:
            self.get_logger().error(
                f"{others} other publisher(s) on /apriltag/odom (another localizer?). Stop them.",
                throttle_duration_sec=5.0,
            )

    # -- inputs ------------------------------------------------------------------

    def _on_joints(self, msg):
        values = {n: float(v) for n, v in zip(msg.name, msg.position) if n in self.chain.names}
        if not values:
            return
        t = _stamp_seconds(msg.header.stamp)
        if t <= 0.0:  # unstamped publisher: arrival time is the best we have
            t = _stamp_seconds(self.get_clock().now().to_msg())
        if not self.joints.items:
            missing = sorted(set(self.chain.names) - set(values))
            if missing:
                self.get_logger().warn(
                    f"d435: {missing} not in the first joint state; taken as 0 until they arrive",
                    throttle_duration_sec=10.0,
                )
            values = {**{n: 0.0 for n in self.chain.names}, **values}
        self.joints.add(t, values)

    def _d435_pose(self, view, stamp):
        """Place the D435 from the torso joints at the image ``stamp``.

        Returns ``{"still": bool, "spans": {...}}``, or None (image skipped) when
        no joint state covers the stamp.
        """
        t = _stamp_seconds(stamp)
        slack = float(self.get_parameter("joint_slack").value)
        q = self.joints.at(t, slack=slack)
        if q is None:
            latest = self.joints.latest()
            if latest is None:
                why = f"no joint states on {self.get_parameter('joint_states_topic').value}"
            else:
                why = (
                    f"newest joint state is {t - latest[0]:+.2f} s from the image stamp "
                    f"(joint_slack {slack} s; joint publisher stalled or clocks differ?)"
                )
            self.get_logger().warn(f"d435: {why}; skipping D435 images", throttle_duration_sec=5.0)
            return None
        still, spans = self.joints.still(
            t, float(self.get_parameter("d435_still_window").value), self.still_tolerances, slack=slack
        )
        view["base_T_camera"] = self.chain.transform(q) @ self.mount
        pose = view["base_T_camera"]
        from wheel_robot_apriltag.d435_calib import quat_from_matrix

        tf = TransformStamped()
        tf.header.stamp = stamp  # the joint values belong to the image time
        tf.header.frame_id = str(self.get_parameter("base_frame").value)
        tf.child_frame_id = "d435_optical"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (float(v) for v in pose[:3, 3])
        q_cam = quat_from_matrix(pose[:3, :3])
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = (float(v) for v in q_cam)
        self.tf.sendTransform(tf)
        readable = {
            n: round(v * 1000.0, 1) if n in self.prismatic else round(math.degrees(v), 2) for n, v in spans.items()
        }
        return {"still": still, "spans": readable}

    def _on_info(self, name, msg):
        if self.views[name].get("from_yaml"):
            return
        if msg.k[0] > 1.0 and msg.k[4] > 1.0:
            view = self.views[name]
            view["K"] = np.array(msg.k, float).reshape(3, 3)
            view["D"] = np.array(msg.d, float) if len(msg.d) in (4, 5, 8, 12, 14) and any(msg.d) else None
            view["from_info"] = True

    def _on_tf(self, msg):
        odom = str(self.get_parameter("odom_frame").value)
        base = str(self.get_parameter("base_frame").value)
        for transform in msg.transforms:
            if transform.header.frame_id != odom or transform.child_frame_id != base:
                continue
            translation = transform.transform.translation
            self._tf_base = (translation.x, translation.y, _yaw_of(transform.transform.rotation))

    def _align_odom(self, msg):
        """Return ``(x, y, yaw)`` and a body twist in the base_link axis convention."""
        p = msg.pose.pose
        src = msg.twist.twist
        axis = math.radians(float(self.get_parameter("odom_axis_deg").value))
        x, y = _rotate_xy(p.position.x, p.position.y, axis)
        pose = (x, y, _yaw_of(p.orientation))
        if abs(axis) < 1.0e-9:
            return pose, src
        vx, vy = _rotate_xy(src.linear.x, src.linear.y, axis)
        twist = Twist()
        twist.linear.x, twist.linear.y, twist.linear.z = vx, vy, src.linear.z
        twist.angular.x, twist.angular.y, twist.angular.z = src.angular.x, src.angular.y, src.angular.z
        return pose, twist

    def _on_odom(self, msg):
        pose, twist = self._align_odom(msg)
        # With publish_odom_tf the TF is this node's own output, not the chassis heading.
        if bool(self.get_parameter("odom_yaw_from_tf").value) and not bool(
            self.get_parameter("publish_odom_tf").value
        ):
            tf_base = self._tf_base
            if tf_base is None:
                if not self._tf_yaw_waiting:
                    self._tf_yaw_waiting = True
                    self.get_logger().warn(
                        "odom_yaw_from_tf: no TF odom -> base_link from the chassis yet; "
                        "holding odometry until it arrives"
                    )
                return
            pose = (pose[0], pose[1], tf_base[2])
        t = _stamp_seconds(msg.header.stamp)
        self.buffer.add(t, pose)
        if self.prev_odom_pose is not None:
            moved = math.hypot(pose[0] - self.prev_odom_pose[0], pose[1] - self.prev_odom_pose[1])
            self.filter.grow(moved, wrap(pose[2] - self.prev_odom_pose[2]))
        self.prev_odom_pose = pose
        self.last_odom = (msg.header.stamp, pose, twist)
        if not self.filter.initialized and self.init_text != "tags":
            self._init_from_text(pose)
        if self.filter.initialized:
            self._publish(msg.header.stamp, pose, twist)

    def _init_from_text(self, odom_pose):
        try:
            goal = self.map.parse_goal(self.init_text)
        except ValueError as error:
            self.get_logger().error(f"init: {error}; waiting for tags instead")
            self.init_text = "tags"
            return
        yaw = goal.yaw if goal.yaw is not None else 0.0
        self.filter.reset((goal.x, goal.y, yaw), odom_pose, sigma_xy=0.05, sigma_yaw=math.radians(5.0))
        self.get_logger().info(f"initial pose from '{goal.name}': ({goal.x:.3f}, {goal.y:.3f}) yaw {math.degrees(yaw):.1f} deg")

    def _on_image(self, name, msg):
        view = self.views[name]
        now = time.monotonic()
        rate = float(self.get_parameter("max_rate").value)
        if rate > 0 and now - view["last"] < 1.0 / rate:
            return
        with self._detect_lock:
            worker = self._worker
            pending = self._pending is not None
        if pending or (worker is not None and worker.is_alive()):
            return
        view["last"] = now
        torso = None  # D435 with a calibrated mount: {"still", "spans"} at the image stamp
        if name == "d435" and self.mount is not None:
            torso = self._d435_pose(view, msg.header.stamp)
            if torso is None:
                return
        gray = _gray(msg)
        if gray is None:
            return
        if bool(self.get_parameter("flip_vertical").value):
            gray = np.ascontiguousarray(gray[::-1])
        height, width = gray.shape[:2]
        if view["size"] != (width, height):
            view["size"] = (width, height)
            if view.get("yaml_size") and view["yaml_size"] != (width, height):
                # A lens file for another resolution: right only if the stream is a plain
                # resize of the calibrated image (no crop), so say so loudly.
                sx, sy = width / view["yaml_size"][0], height / view["yaml_size"][1]
                view["K"] = np.diag([sx, sy, 1.0]) @ view["yaml_K"]
                self.get_logger().warn(
                    f"{name}: images are {width}x{height} but the lens file is "
                    f"{view['yaml_size'][0]}x{view['yaml_size'][1]}: K scaled by ({sx:.3f}, {sy:.3f}). "
                    "Recalibrate the lens at this resolution if the stream is cropped."
                )
            elif not view["from_info"]:
                camera = dict(view["map_camera"])
                camera["width"], camera["height"] = float(width), float(height)
                view["K"] = default_intrinsics(camera)
                self.get_logger().info(
                    f"{name}: default K for {width}x{height} (no CameraInfo yet)",
                    throttle_duration_sec=30.0,
                )
        stamp = Time(sec=int(msg.header.stamp.sec), nanosec=int(msg.header.stamp.nanosec))
        thread = threading.Thread(
            target=self._detect_tags, args=(name, stamp, gray, torso), daemon=True
        )
        with self._detect_lock:
            if (self._worker is not None and self._worker.is_alive()) or self._pending is not None:
                return
            self._worker_started = time.monotonic()
            self._worker = thread
        thread.start()

    def _detect_tags(self, name, stamp, gray, torso):
        try:
            with self._detect_lock:
                detector = self.detector
            found = detector.detect(gray)
        except Exception:
            self.get_logger().error(f"{name}: tag detect failed\n{traceback.format_exc()}")
            with self._detect_lock:
                if self._worker is threading.current_thread():
                    self._worker = None
            return
        with self._detect_lock:
            if self._worker is not threading.current_thread():
                return
            self._pending = (name, stamp, found, torso)
            self._worker = None

    def _watch_detector(self):
        worker = self._worker
        if worker is None or not worker.is_alive():
            return
        if time.monotonic() - self._worker_started < 1.0:
            return
        # detect() is inside OpenCV and will not return. Drop that detector;
        # the stuck thread is abandoned and the next frame starts a new one.
        self.get_logger().warn(
            "AprilTag detection stalled; dropping this frame",
            throttle_duration_sec=2.0,
        )
        with self._detect_lock:
            self.detector = Detector()
            self._worker = None

    def _take_detection(self):
        with self._detect_lock:
            pending = self._pending
            self._pending = None
        if pending is None:
            return
        self._finish_image(*pending)

    def _finish_image(self, name, stamp, detections, torso):
        view = self.views[name]
        t = _stamp_seconds(stamp)
        odom_pose = self.buffer.at(t)
        status = {"camera": name, "seen": sorted(i for i, _ in detections)}
        if torso is not None:
            status["torso_still"] = torso["still"]
            status["torso_span"] = torso["spans"]  # change in the window: deg, lift in mm
        moving = torso is not None and not torso["still"]
        if torso is not None and torso["still"]:
            # Arm targets need no chassis pose, so this comes before the odometry check.
            self._measure_pallet_waist(detections, view, stamp)
        if odom_pose is None:
            status["skipped"] = "no odometry at the image time"
            self._status(status)
            return
        accepted, rejected = measure_floor(
            detections,
            self.tags,
            view["K"],
            view["base_T_camera"],
            view["D"],
            max_distance=float(self.get_parameter("max_tag_distance").value),
            max_error_px=float(self.get_parameter("max_reprojection_px").value),
        )
        kept, dropped = consistent(accepted)
        rejected += [(m.tag_id, "disagrees with the other tags") for m in dropped]
        if kept and bool(self.get_parameter("joint_tag_fit").value):
            tilt_names = [n.strip() for n in str(self.get_parameter("tilt_cameras").value).split(",")]
            tilt_on = bool(self.get_parameter("fit_camera_tilt").value) and name in tilt_names
            tilt = self.camera_tilt.get(name, (0.0, 0.0)) if tilt_on else (0.0, 0.0)
            joint = refine_planar(
                kept, detections, self.tags, view["K"], view["base_T_camera"], view["D"],
                base_height=float(self.get_parameter("base_height").value),
                tilt=tilt, fit_tilt=tilt_on and len(kept) >= 2,
                tilt_sigma=math.radians(float(self.get_parameter("tilt_sigma_deg").value)),
            )
            limit = float(self.get_parameter("max_reprojection_px").value)
            nearest = min(kept, key=lambda m: m.distance)
            if joint is not None and tilt_on and max(abs(v) for v in joint.tilt) > math.radians(
                float(self.get_parameter("tilt_max_deg").value)
            ):
                joint = None
            if joint is not None and joint.error_px <= limit and math.hypot(
                joint.pose[0] - nearest.pose[0], joint.pose[1] - nearest.pose[1]
            ) <= 0.15:
                kept = [joint]
                status["joint_fit_px"] = round(joint.error_px, 2)
                if tilt_on:
                    if len(joint.ids) >= 2 and not moving:
                        w = float(self.get_parameter("tilt_smoothing").value)
                        self.camera_tilt[name] = tuple((1.0 - w) * t + w * j for t, j in zip(tilt, joint.tilt))
                    status["tilt_deg"] = [round(math.degrees(v), 2) for v in self.camera_tilt.get(name, tilt)]
        used = []
        if kept and moving:
            # The camera pose is only as good as the joints at this stamp; the
            # chassis camera and wheel odometry carry the pose meanwhile.
            rejected += [(i, "torso moving") for m in kept for i in m.ids]
        elif kept:
            used = self._fuse(kept, odom_pose, stamp, rejected)
        status.update(
            {
                "used": used,
                "rejected": [f"{i}: {why}" for i, why in rejected],
                "sigma_cm": round(self.filter.sigma()[0] * 100, 2) if self.filter.initialized else None,
                "sigma_deg": round(math.degrees(self.filter.sigma()[1]), 2) if self.filter.initialized else None,
            }
        )
        self._status(status)
        self._publish_seen(name, detections, view, odom_pose, used, rejected)
        if not moving:
            self._measure_pallet(name, detections, view, odom_pose, stamp)

    # -- fusion ------------------------------------------------------------------

    def _fuse(self, kept, odom_pose, stamp, rejected):
        if not self.filter.initialized:
            nearest = min(kept, key=lambda m: m.distance)
            if sum(len(m.ids) for m in kept) < 2 and nearest.distance > 2.0:
                rejected.append((nearest.tag_id, "first fix needs 2 tags or one within 2 m"))
                return []
            sigma_xy, sigma_yaw = measurement_noise(nearest.distance)
            self.filter.reset(nearest.pose, odom_pose, sigma_xy, sigma_yaw)
            for m in kept:
                if m is not nearest:
                    self.filter.update(m.pose, odom_pose, *measurement_noise(m.distance), gate=False)
            self.get_logger().info(
                f"localized from tags {[i for m in kept for i in m.ids]}: "
                f"({self.filter.world(odom_pose)[0]:.3f}, {self.filter.world(odom_pose)[1]:.3f})"
            )
            self._publish_fix(kept, odom_pose, stamp)
            return [i for m in kept for i in m.ids]
        used = []
        for m in sorted(kept, key=lambda m: m.distance):
            ok, nis = self.filter.update(m.pose, odom_pose, *measurement_noise(m.distance))
            if ok:
                used.extend(m.ids)
            else:
                rejected += [(i, f"outside the expected error (NIS {nis:.0f})") for i in m.ids]
        # Many frames in a row with agreeing tags that the filter refuses:
        # the wheels slipped far more than modelled. Start again from the tags.
        if not used and sum(len(m.ids) for m in kept) >= 2 and self.filter.rejected_in_row >= 15:
            nearest = min(kept, key=lambda m: m.distance)
            self.filter.reset(nearest.pose, odom_pose, *measurement_noise(nearest.distance))
            used = [i for m in kept for i in m.ids]
            self.get_logger().warn(f"re-localized from tags {used} after 15 refused frames")
        if used:
            self._publish_fix([m for m in kept if set(m.ids) & set(used)], odom_pose, stamp)
        return used

    def _publish_fix(self, measurements, odom_pose, stamp):
        self.fix_count += 1
        weights = [1.0 / measurement_noise(m.distance)[0] ** 2 for m in measurements]
        total = sum(weights)
        x = sum(w * m.pose[0] for w, m in zip(weights, measurements)) / total
        y = sum(w * m.pose[1] for w, m in zip(weights, measurements)) / total
        yaw = math.atan2(
            sum(w * math.sin(m.pose[2]) for w, m in zip(weights, measurements)),
            sum(w * math.cos(m.pose[2]) for w, m in zip(weights, measurements)),
        )
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self.get_parameter("world_frame").value)
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        var = 1.0 / total
        msg.pose.covariance[0] = var
        msg.pose.covariance[7] = var
        msg.pose.covariance[35] = min(measurement_noise(m.distance)[1] for m in measurements) ** 2
        self.fix_pub.publish(msg)

    # -- outputs -----------------------------------------------------------------

    def _publish(self, stamp, odom_pose, twist):
        world = self.filter.world(odom_pose)
        frames = (
            str(self.get_parameter("world_frame").value),
            str(self.get_parameter("odom_frame").value),
            str(self.get_parameter("base_frame").value),
        )
        out = Odometry()
        out.header.stamp = stamp
        out.header.frame_id = frames[0]
        out.child_frame_id = frames[2]
        out.pose.pose.position.x = world[0]
        out.pose.pose.position.y = world[1]
        out.pose.pose.orientation.z = math.sin(world[2] / 2.0)
        out.pose.pose.orientation.w = math.cos(world[2] / 2.0)
        P = self.filter.P
        out.pose.covariance[0] = float(P[0, 0])
        out.pose.covariance[1] = float(P[0, 1])
        out.pose.covariance[6] = float(P[1, 0])
        out.pose.covariance[7] = float(P[1, 1])
        out.pose.covariance[35] = float(P[2, 2])
        out.twist.twist = twist
        self.odom_pub.publish(out)
        smooth = self.blender.update(self.filter.C, odom_pose, _stamp_seconds(stamp))
        out.pose.pose.position.x = smooth[0]
        out.pose.pose.position.y = smooth[1]
        out.pose.pose.orientation.z = math.sin(smooth[2] / 2.0)
        out.pose.pose.orientation.w = math.cos(smooth[2] / 2.0)
        self.smooth_pub.publish(out)
        if not bool(self.get_parameter("publish_tf").value):
            return
        if str(self.get_parameter("tf_stamp").value) == "now":
            stamp = self.get_clock().now().to_msg()
        base_height = float(self.get_parameter("base_height").value)
        # world -> odom * (chassis odom -> base_link) must be the tag pose.
        # Publishing filter.C assumes the TF yaw matches /controller/odom. On the
        # Linkhou chassis it does not: the message yaw stays 0 while the TF yaw
        # is the wheel heading, and the mesh then faces away from the tags.
        correction = self.filter.C
        tf_base = self._tf_base
        if tf_base is not None and not bool(self.get_parameter("publish_odom_tf").value):
            gap = wrap(tf_base[2] - odom_pose[2])
            if abs(gap) > math.radians(1.0) and not self._tf_yaw_noted:
                self._tf_yaw_noted = True
                self.get_logger().warn(
                    f"chassis TF yaw {math.degrees(tf_base[2]):.1f} deg != "
                    f"/controller/odom yaw {math.degrees(odom_pose[2]):.1f} deg; "
                    "world -> odom follows the TF so the model faces the tags"
                )
            correction = compose(world, inverse(tf_base))
        transforms = [_transform(stamp, frames[0], frames[1], correction, z=base_height)]
        if bool(self.get_parameter("publish_odom_tf").value):
            transforms.append(_transform(stamp, frames[1], frames[2], odom_pose))
        transforms.append(_transform(stamp, frames[0], str(self.get_parameter("pallet_frame").value), self.pallet_pose))
        self.tf.sendTransform(transforms)

    def _publish_seen(self, name, detections, view, odom_pose, used, rejected):
        """Lines from the camera (at its estimated pose) to each tag this image read."""
        if not detections:
            return
        from builtin_interfaces.msg import Duration as DurationMsg
        from geometry_msgs.msg import Point

        world_frame = str(self.get_parameter("world_frame").value)
        if self.filter.initialized:
            world_T_base = _planar_matrix(
                self.filter.world(odom_pose), z=float(self.get_parameter("base_height").value)
            )
            camera = (world_T_base @ view["base_T_camera"])[:3, 3]
        else:
            camera = None
        refused = {tag_id: why for tag_id, why in rejected}
        lifetime = float(self.get_parameter("seen_lifetime").value)
        life = DurationMsg(sec=int(lifetime), nanosec=int((lifetime % 1.0) * 1e9))
        stamp = self.get_clock().now().to_msg()
        array = MarkerArray()
        for k, (tag_id, _corners) in enumerate(detections):
            tag = self.tags.get(tag_id)
            if tag is None:
                continue
            center = np.asarray(tag["center"], float)
            if tag.get("kind") == "pallet":
                rgb, state = (0.3, 0.6, 1.0), "pallet"
            elif camera is None:
                rgb, state = (0.7, 0.7, 0.7), "seen"
            elif tag_id in used:
                rgb, state = (0.2, 1.0, 0.3), "used"
            else:
                rgb, state = (1.0, 0.55, 0.1), "refused"
            ns = f"{name}"
            box = Marker()
            box.header.frame_id = world_frame
            box.header.stamp = stamp
            box.ns, box.id, box.type, box.action = ns, 2 * k, Marker.CUBE, Marker.ADD
            box.pose.position.x, box.pose.position.y, box.pose.position.z = (float(v) for v in center)
            box.pose.orientation.w = 1.0
            size = float(tag["size"]) * 1.25
            if tag.get("kind") == "pallet":
                box.scale.x = box.scale.y = box.scale.z = size
            else:
                box.scale.x, box.scale.y, box.scale.z = size, size, 0.01
            box.color.r, box.color.g, box.color.b, box.color.a = (*rgb, 0.6)
            box.lifetime = life
            array.markers.append(box)
            label = Marker()
            label.header.frame_id = world_frame
            label.header.stamp = stamp
            label.ns, label.id, label.type, label.action = ns, 2 * k + 1, Marker.TEXT_VIEW_FACING, Marker.ADD
            label.pose.position.x, label.pose.position.y = float(center[0]), float(center[1])
            label.pose.position.z = float(center[2]) + 0.15
            label.pose.orientation.w = 1.0
            label.scale.z = 0.08
            distance = "" if camera is None else f" {float(np.linalg.norm(center - camera)):.2f} m"
            label.text = f"{tag_id} {state}{distance}"
            if tag_id in refused and state == "refused":
                label.text += f" ({refused[tag_id]})"
            label.color.r, label.color.g, label.color.b, label.color.a = (*rgb, 1.0)
            label.lifetime = life
            array.markers.append(label)
            if camera is not None:
                ray = Marker()
                ray.header.frame_id = world_frame
                ray.header.stamp = stamp
                ray.ns, ray.id, ray.type, ray.action = f"{name}_rays", k, Marker.LINE_LIST, Marker.ADD
                ray.pose.orientation.w = 1.0
                ray.scale.x = 0.01
                ray.points = [
                    Point(x=float(camera[0]), y=float(camera[1]), z=float(camera[2])),
                    Point(x=float(center[0]), y=float(center[1]), z=float(center[2])),
                ]
                ray.color.r, ray.color.g, ray.color.b, ray.color.a = (*rgb, 0.9)
                ray.lifetime = life
                array.markers.append(ray)
        self.seen_pub.publish(array)

    def _status(self, status):
        self.status_pub.publish(String(data=json.dumps(status)))

    def _measure_pallet(self, name, detections, view, odom_pose, stamp):
        if not self.filter.initialized:
            return
        world_T_base = _planar_matrix(self.filter.world(odom_pose), z=float(self.get_parameter("base_height").value))
        offsets = []
        for tag_id, corners in detections:
            tag = self.tags.get(tag_id)
            if tag is None or tag.get("kind") != "pallet":
                continue
            solved = solve_tag(corners, tag["size"], view["K"], view["D"])
            if solved is None or solved[1] > 2.0 or np.linalg.norm(solved[0][:3, 3]) > 1.5:
                continue
            measured = world_T_base @ view["base_T_camera"] @ solved[0]
            # The map puts the pallet centre on the origin with yaw 0; this is where it really is.
            offset = measured @ np.linalg.inv(tag_in_world(tag))
            offsets.append((float(offset[0, 3]), float(offset[1, 3]), math.atan2(offset[1, 0], offset[0, 0])))
        if not offsets:
            return
        x = sum(o[0] for o in offsets) / len(offsets)
        y = sum(o[1] for o in offsets) / len(offsets)
        yaw = math.atan2(sum(math.sin(o[2]) for o in offsets), sum(math.cos(o[2]) for o in offsets))
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self.get_parameter("world_frame").value)
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        self.pallet_pub.publish(msg)
        self.pallet_pose = (x, y, yaw)
        if not self.pallet_measured:
            self.pallet_measured = True
            self.get_logger().info("TF world -> pallet now follows the measured pallet")
        self.get_logger().info(
            f"pallet seen by {name}: centre ({x * 100:+.1f}, {y * 100:+.1f}) cm from the map, yaw {math.degrees(yaw):+.1f} deg",
            throttle_duration_sec=3.0,
        )

    def _measure_pallet_waist(self, detections, view, stamp):
        """Pallet centre in the waist frame (where the arms are mounted): ``mount @ camera_T_tag``.

        Neither the torso joints nor the chassis localization enter, so their
        errors do not reach arm targets. Same tag checks as ``_measure_pallet``.
        """
        from wheel_robot_apriltag.d435_calib import average_poses, quat_from_matrix

        poses = []
        for tag_id, corners in detections:
            tag = self.tags.get(tag_id)
            if tag is None or tag.get("kind") != "pallet":
                continue
            solved = solve_tag(corners, tag["size"], view["K"], view["D"])
            if solved is None or solved[1] > 2.0 or np.linalg.norm(solved[0][:3, 3]) > 1.5:
                continue
            # The map puts the pallet centre on its origin, so tag_in_world is pallet_T_tag.
            poses.append(self.mount @ solved[0] @ np.linalg.inv(tag_in_world(tag)))
        if not poses:
            return
        pose = average_poses(poses)
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.chain.tip
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in pose[:3, 3])
        q = quat_from_matrix(pose[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in q
        )
        self.pallet_waist_pub.publish(msg)

    def _publish_markers(self):
        array = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for index, tag in enumerate(self.tags.values()):
            marker = Marker()
            marker.header.frame_id = str(self.get_parameter("world_frame").value)
            marker.header.stamp = stamp
            marker.ns = "apriltag"
            marker.id = index
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            m = tag_in_world(tag)
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = (float(v) for v in m[:3, 3])
            yaw = math.atan2(m[1, 0], m[0, 0])
            marker.pose.orientation.z = math.sin(yaw / 2.0)
            marker.pose.orientation.w = math.cos(yaw / 2.0)
            size = float(tag["size"])
            if tag["kind"] == "pallet":
                # Marker x is the tag's right axis; y is the (horizontal) normal; z is up.
                marker.scale.x, marker.scale.y, marker.scale.z = size, 0.01, size
                marker.color.r, marker.color.g, marker.color.b = 0.95, 0.55, 0.1
            else:
                marker.scale.x, marker.scale.y, marker.scale.z = size, size, 0.005
                marker.color.r, marker.color.g, marker.color.b = 0.1, 0.1, 0.1
            marker.color.a = 0.9
            array.markers.append(marker)
        self.marker_pub.publish(array)


def _transform(stamp, parent, child, pose, z=0.0):
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x = float(pose[0])
    tf.transform.translation.y = float(pose[1])
    tf.transform.translation.z = float(z)
    tf.transform.rotation.z = math.sin(pose[2] / 2.0)
    tf.transform.rotation.w = math.cos(pose[2] / 2.0)
    return tf


def main():
    rclpy.init()
    node = TileLocalize()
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
