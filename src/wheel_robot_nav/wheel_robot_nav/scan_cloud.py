"""Publish the Isaac laser scan as the point cloud Nav2 and localization use.

The stage publishes a 16-beam scan on ``/scan``. ``lidar_localization`` and
the Nav2 costmaps subscribe to ``/points``.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2


class ScanCloud(Node):
    def __init__(self):
        super().__init__("scan_cloud")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("cloud_topic", "/points")
        cloud = self.get_parameter("cloud_topic").value
        scan = self.get_parameter("scan_topic").value
        # Reliable on both sides. lidar_localization subscribes reliably, and a
        # best-effort publisher would never deliver the cloud to it.
        qos = QoSProfile(depth=5)
        self._pub = self.create_publisher(PointCloud2, cloud, qos)
        self.create_subscription(LaserScan, scan, self._on_scan, qos)

    def _on_scan(self, msg):
        points = []
        angle = msg.angle_min
        for reading in msg.ranges:
            if math.isfinite(reading) and msg.range_min < reading < msg.range_max:
                points.append((reading * math.cos(angle), reading * math.sin(angle), 0.0))
            angle += msg.angle_increment
        if not points:
            return
        self._pub.publish(point_cloud2.create_cloud_xyz32(msg.header, points))


def main():
    rclpy.init()
    node = ScanCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
