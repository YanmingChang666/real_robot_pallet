"""Solve the chassis pose from ceiling AprilTags.

Subscribes to the upward camera on the palletizing scene and publishes
``/apriltag/odom``. It does not publish ``base_link`` unless ``publish_tf``
is set: Nav2's lidar localization already owns ``odom`` -> ``base_link``, and
a second parent makes Nav2 drop the transform as TF_OLD_DATA. The tag family
is tag36h11, detected with the ``apriltag`` package
(https://github.com/lecrapouille/apriltag).
"""

import math
import threading
import time

import numpy as np

try:
    import apriltag
except ImportError as error:  # pragma: no cover - import guard
    apriltag = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

import cv2
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster

from wheel_robot_apriltag.tags import (
    base_from_detections,
    camera_matrix,
    nominal_intrinsics,
)


def _gray(msg):
    channels = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
    count = channels.get(msg.encoding)
    if count is None or msg.height == 0 or msg.width == 0:
        return None
    rows = np.frombuffer(msg.data, dtype=np.uint8)
    if rows.size < msg.height * msg.step:
        return None
    rows = rows.reshape(msg.height, msg.step)
    image = rows[:, : msg.width * count]
    if count == 1:
        return np.ascontiguousarray(image)
    image = image.reshape(msg.height, msg.width, count)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if msg.encoding == "bgr8":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if msg.encoding == "rgba8":
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)


class AprilTagLocalize(Node):
    def __init__(self):
        super().__init__("apriltag_localize")
        if apriltag is None:
            raise RuntimeError(
                "apriltag is not installed. Install it with the system Python: pip3 install --user apriltag"
            ) from _IMPORT_ERROR
        self.declare_parameter("image_topic", "/apriltag/image_raw")
        self.declare_parameter("info_topic", "/apriltag/camera_info")
        self.declare_parameter("max_jump", 1.2)
        self.declare_parameter("publish_tf", False)
        fx, fy, cx, cy = nominal_intrinsics()
        self.matrix = camera_matrix(fx, fy, cx, cy)
        # Full-resolution detection with several threads wedged the node after
        # the first frame, so the pose topic went silent. Half resolution on
        # one thread still sees the ceiling tag and keeps up with the camera.
        self.detector = self._new_detector()
        self.pose = None
        self._logged = False
        self._worker = None
        self._worker_started = 0.0
        self._lock = threading.Lock()
        self.odom_pub = self.create_publisher(Odometry, "apriltag/odom", 10)
        self.tf = TransformBroadcaster(self)
        image = self.get_parameter("image_topic").value
        info = self.get_parameter("info_topic").value
        # The stage camera publishes reliable images. A best-effort subscriber
        # is handed one frame and then nothing else, so the pose freezes.
        qos = QoSProfile(depth=5)
        cv2.setNumThreads(1)
        self.create_subscription(Image, image, self._on_image, qos)
        self.create_subscription(CameraInfo, info, self._on_info, qos)
        self.create_timer(0.5, self._watch_detector)
        self.get_logger().info(
            f"AprilTag localization started, subscribed to {image}. Pose is published on /apriltag/odom."
        )

    def _on_info(self, msg):
        if msg.k[0] <= 1.0 or msg.k[4] <= 1.0:
            return
        self.matrix = camera_matrix(msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _new_detector(self):
        return apriltag.Detector(
            apriltag.DetectorOptions(families="tag36h11", nthreads=1, quad_decimate=2.0)
        )

    def _watch_detector(self):
        worker = self._worker
        if worker is None or not worker.is_alive():
            return
        if time.monotonic() - self._worker_started < 1.0:
            return
        # detect() is inside the C library and will not return. Drop that
        # detector and let the next frame start a new one; the stuck thread
        # is abandoned.
        self.get_logger().warn("AprilTag detection stalled, switching to a new detector", throttle_duration_sec=2.0)
        with self._lock:
            self.detector = self._new_detector()
            self._worker = None

    def _on_image(self, msg):
        worker = self._worker
        if worker is not None and worker.is_alive():
            return
        gray = _gray(msg)
        if gray is None:
            self.get_logger().warn(f"Unrecognized image encoding {msg.encoding}", throttle_duration_sec=5.0)
            return
        self._worker_started = time.monotonic()
        self._worker = threading.Thread(target=self._solve, args=(gray,), daemon=True)
        self._worker.start()

    def _solve(self, gray):
        with self._lock:
            detector = self.detector
        found = detector.detect(gray)
        if self._worker is not threading.current_thread():
            return
        detections = [(int(item.tag_id), item.corners) for item in found]
        solved = base_from_detections(detections, self.matrix)
        if solved is None:
            if not self._logged:
                self.get_logger().info("No ceiling AprilTag seen yet.", throttle_duration_sec=2.0)
            return
        limit = float(self.get_parameter("max_jump").value)
        if self.pose is not None and math.hypot(solved[0] - self.pose[0], solved[1] - self.pose[1]) > limit:
            self.get_logger().warn(
                f"Pose jumped {math.hypot(solved[0] - self.pose[0], solved[1] - self.pose[1]):.2f} m, dropping this frame",
                throttle_duration_sec=2.0,
            )
            return
        self.pose = _blend(self.pose, solved)
        self._publish(self.pose)
        if not self._logged:
            self._logged = True
            x, y, yaw = self.pose
            self.get_logger().info(
                f"Saw {len(detections)} tags, chassis ({x:.3f}, {y:.3f}) yaw {yaw:.3f}"
            )

    def _publish(self, pose):
        x, y, yaw = pose
        stamp = self.get_clock().now().to_msg()
        half = yaw / 2.0
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "world"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(x)
        odom.pose.pose.position.y = float(y)
        odom.pose.pose.orientation.z = math.sin(half)
        odom.pose.pose.orientation.w = math.cos(half)
        odom.pose.covariance[0] = 0.0004
        odom.pose.covariance[7] = 0.0004
        odom.pose.covariance[35] = 0.0009
        self.odom_pub.publish(odom)
        if not bool(self.get_parameter("publish_tf").value):
            return
        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = "world"
        transform.child_frame_id = "base_link"
        transform.transform.translation.x = float(x)
        transform.transform.translation.y = float(y)
        transform.transform.rotation.z = math.sin(half)
        transform.transform.rotation.w = math.cos(half)
        self.tf.sendTransform(transform)


def _blend(previous, measured, alpha=0.7):
    if previous is None:
        return measured
    yaw = math.atan2(
        (1.0 - alpha) * math.sin(previous[2]) + alpha * math.sin(measured[2]),
        (1.0 - alpha) * math.cos(previous[2]) + alpha * math.cos(measured[2]),
    )
    return (
        (1.0 - alpha) * previous[0] + alpha * measured[0],
        (1.0 - alpha) * previous[1] + alpha * measured[1],
        yaw,
    )


def main():
    rclpy.init()
    node = AprilTagLocalize()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
