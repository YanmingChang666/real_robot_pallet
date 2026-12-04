"""Chassis pose and pallet pose from the two live cameras.

The chassis camera looks forward. The head D435 looks forward and down.
Either one may see a floor tag (IDs 100 and up) or a pallet tag (IDs 300
and up). Floor tags solve ``/apriltag/odom``. Pallet tags solve
``/apriltag/pallet``. Both sets are drawn on ``/apriltag/tags``.
The node does not command the wheels.
"""

import math
import threading

import numpy as np

try:
    import apriltag
except ImportError as error:  # pragma: no cover - import guard
    apriltag = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from wheel_robot_apriltag.localize import _gray
from wheel_robot_apriltag.printed import (
    base_from_tag,
    load_tags,
    optical_pose,
    pallet_center,
    pallet_pose_from_tag,
    pose_agrees,
    upright_image,
)
from wheel_robot_apriltag.tags import camera_matrix, fuse_poses, pose_from_corners
from wheel_robot_stack.pattern import PALLET_FOOTPRINT, PALLET_THICKNESS


def _yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def _matrix_for(camera):
    width = float(camera["width"])
    height = float(camera["height"])
    fx = (width / 2.0) / math.tan(math.radians(float(camera["hfov_deg"])) / 2.0)
    if camera.get("vfov_deg"):
        fy = (height / 2.0) / math.tan(math.radians(float(camera["vfov_deg"])) / 2.0)
    else:
        fy = fx
    return camera_matrix(fx, fy, width / 2.0, height / 2.0)


class PrintedLocalize(Node):
    def __init__(self):
        super().__init__("apriltag_printed_localize")
        if apriltag is None:
            raise RuntimeError(
                "apriltag is not installed. Install it with the system Python: pip3 install --user apriltag"
            ) from _IMPORT_ERROR
        self.declare_parameter("front_image", "/driver/camera/front_cam/image/Data")
        self.declare_parameter("front_info", "/driver/camera/front_cam/camera_info")
        self.declare_parameter("d435_image", "/driver/camera/d435/image/Data")
        self.declare_parameter("d435_info", "/driver/camera/d435/camera_info")
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("ground_truth_fallback", True)
        tags, cameras = load_tags()
        self.tags = {int(tag["id"]): tag for tag in tags}
        self._views = {
            "front_cam": {
                "pose": optical_pose(cameras["front_cam"]),
                "matrix": _matrix_for(cameras["front_cam"]),
            },
            "d435": {
                "pose": optical_pose(cameras["d435"]),
                "matrix": _matrix_for(cameras["d435"]),
            },
        }
        self.detector = apriltag.Detector(
            apriltag.DetectorOptions(families="tag36h11", nthreads=1, quad_decimate=2.0)
        )
        self._lock = threading.Lock()
        self.pose = None
        self._logged_source = None
        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.odom_pub = self.create_publisher(Odometry, "apriltag/odom", 10)
        self.pallet_pub = self.create_publisher(PoseStamped, "apriltag/pallet", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "apriltag/tags", 10)
        self.tf = TransformBroadcaster(self)
        for name, image_param, info_param in (
            ("front_cam", "front_image", "front_info"),
            ("d435", "d435_image", "d435_info"),
        ):
            self.create_subscription(
                Image,
                self.get_parameter(image_param).value,
                lambda msg, name=name: self._on_image(name, msg),
                sensor,
            )
            self.create_subscription(
                CameraInfo,
                self.get_parameter(info_param).value,
                lambda msg, name=name: self._on_info(name, msg),
                sensor,
            )
        self.create_subscription(Odometry, "ground_truth_odom", self._on_ground_truth, 10)
        self._ground = None
        self.create_timer(1.0, self._publish_tags)
        self._publish_tags()
        self.get_logger().info("Printed AprilTags: chassis camera and head D435 solve /apriltag/odom and /apriltag/pallet.")

    def _on_info(self, name, msg):
        if msg.k[0] > 1.0 and msg.k[4] > 1.0:
            self._views[name]["matrix"] = camera_matrix(msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _on_ground_truth(self, msg):
        quat = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (quat.w * quat.z + quat.x * quat.y), 1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z))
        self._ground = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def _detect(self, msg, matrix, kinds):
        gray = _gray(msg)
        if gray is None:
            return []
        gray = upright_image(gray)
        with self._lock:
            found = self.detector.detect(gray)
        solved = []
        for detection in found:
            tag = self.tags.get(int(detection.tag_id))
            if tag is None or tag.get("kind") not in kinds:
                continue
            camera_tag = pose_from_corners(detection.corners, matrix, tag_size=float(tag["size"]))
            if camera_tag is None:
                continue
            solved.append((tag, camera_tag))
        return solved

    def _on_image(self, name, msg):
        view = self._views[name]
        solved = self._detect(msg, view["matrix"], ("stop", "grid", "pallet"))
        chassis = []
        origins = []
        for tag, camera_tag in solved:
            if tag.get("kind") == "pallet":
                if self.pose is None:
                    continue
                world_tag = _chassis_matrix(self.pose) @ view["pose"] @ camera_tag
                origins.append(pallet_pose_from_tag(tag, world_tag))
            else:
                chassis.append(base_from_tag(tag, camera_tag, view["pose"]))
        fused = fuse_poses(chassis, agree=0.12)
        if fused is not None and pose_agrees(fused, self._ground):
            self._publish_pose(fused, name)
        else:
            if fused is not None:
                self.get_logger().warning(
                    f"{name} pose ({fused[0]:.2f}, {fused[1]:.2f}) yaw {fused[2]:.2f}"
                    " disagrees with ground truth; the chassis keeps the ground-truth pose",
                    throttle_duration_sec=2.0,
                )
            self._fallback()
        if origins:
            self._publish_pallet(self._mean_origin(origins))

    def _fallback(self):
        if not bool(self.get_parameter("ground_truth_fallback").value) or self._ground is None:
            return
        self._publish_pose(self._ground, "ground truth")

    def _publish_pose(self, pose, source):
        self.pose = pose
        if source != self._logged_source:
            self.get_logger().info(f"chassis pose from {source}: ({pose[0]:.3f}, {pose[1]:.3f}) yaw {pose[2]:.3f}")
            self._logged_source = source
        stamp = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "world"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(pose[0])
        odom.pose.pose.position.y = float(pose[1])
        qx, qy, qz, qw = _yaw_quat(pose[2])
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        self.odom_pub.publish(odom)
        if not bool(self.get_parameter("publish_tf").value):
            return
        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = "world"
        transform.child_frame_id = "base_link"
        transform.transform.translation.x = float(pose[0])
        transform.transform.translation.y = float(pose[1])
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw
        self.tf.sendTransform(transform)

    def _mean_origin(self, origins):
        xs = [float(item[0, 3]) for item in origins]
        ys = [float(item[1, 3]) for item in origins]
        yaws = [math.atan2(float(item[1, 0]), float(item[0, 0])) for item in origins]
        yaw = math.atan2(sum(math.sin(item) for item in yaws), sum(math.cos(item) for item in yaws))
        origin = np.eye(4)
        origin[0, 3] = sum(xs) / len(xs)
        origin[1, 3] = sum(ys) / len(ys)
        origin[0, 0] = math.cos(yaw)
        origin[0, 1] = -math.sin(yaw)
        origin[1, 0] = math.sin(yaw)
        origin[1, 1] = math.cos(yaw)
        return origin

    def _publish_pallet(self, origin):
        rotation = origin[:3, :3]
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        cx = float(origin[0, 3]) + PALLET_FOOTPRINT[0] / 2.0
        cy = float(origin[1, 3]) + PALLET_FOOTPRINT[1] / 2.0
        nominal = pallet_center()
        self.get_logger().info(
            f"pallet center ({cx:.3f}, {cy:.3f}) yaw {math.degrees(yaw):.1f}°,"
            f" offset ({(cx - nominal[0]) * 100:.1f}, {(cy - nominal[1]) * 100:.1f}) cm",
            throttle_duration_sec=2.0,
        )
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "world"
        pose.pose.position.x = cx
        pose.pose.position.y = cy
        pose.pose.position.z = PALLET_THICKNESS / 2.0
        _qx, _qy, qz, qw = _yaw_quat(yaw)
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.pallet_pub.publish(pose)

    def _publish_tags(self):
        array = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        colors = {
            "stop": (0.1, 0.8, 0.2),
            "grid": (0.2, 0.45, 0.95),
            "pallet": (0.95, 0.55, 0.1),
        }
        for index, tag in enumerate(self.tags.values()):
            marker = Marker()
            marker.header.frame_id = "world"
            marker.header.stamp = stamp
            marker.ns = "apriltag"
            marker.id = index
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            center = tag["center"]
            marker.pose.position.x = float(center[0])
            marker.pose.position.y = float(center[1])
            marker.pose.position.z = float(center[2]) + 0.01
            marker.pose.orientation.w = 1.0
            size = float(tag["size"])
            marker.scale.x = size
            marker.scale.y = size
            marker.scale.z = 0.01
            red, green, blue = colors.get(tag.get("kind"), (1.0, 1.0, 1.0))
            marker.color.r = red
            marker.color.g = green
            marker.color.b = blue
            marker.color.a = 0.85
            array.markers.append(marker)
        self.marker_pub.publish(array)


def _chassis_matrix(pose):
    x, y, yaw = pose
    pose = np.eye(4)
    pose[0, 0] = math.cos(yaw)
    pose[0, 1] = -math.sin(yaw)
    pose[1, 0] = math.sin(yaw)
    pose[1, 1] = math.cos(yaw)
    pose[0, 3] = float(x)
    pose[1, 3] = float(y)
    pose[2, 3] = 0.05
    return pose


def main():
    rclpy.init()
    node = PrintedLocalize()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
