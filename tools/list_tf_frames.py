#!/usr/bin/env python3
"""List TF frames and sensor cloud frame_ids currently visible on the DDS domain.

    source tools/ros_env_real.sh
    python3 tools/list_tf_frames.py
"""

from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage


CLOUDS = (
    "/driver/camera/camera_front/point_cloud/Data",
    "/driver/lidar/point_cloud/Data",
    "/driver/lidar/lidar_front/point_cloud/Data",
    "/driver/lidar/lidar_back/point_cloud/Data",
)


class Probe(Node):
    def __init__(self):
        super().__init__("list_tf_frames")
        self.frames: set[str] = set()
        self.edges: dict[str, str] = {}
        self.clouds: dict[str, tuple] = {}
        sensor = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(TFMessage, "/tf", self._on_tf, 50)
        self.create_subscription(TFMessage, "/tf_static", self._on_tf, 50)
        for topic in CLOUDS:
            self.create_subscription(
                PointCloud2, topic, lambda m, t=topic: self._on_cloud(t, m), sensor
            )

    def _on_tf(self, msg: TFMessage):
        for t in msg.transforms:
            self.frames.add(t.header.frame_id)
            self.frames.add(t.child_frame_id)
            self.edges[t.child_frame_id] = t.header.frame_id

    def _on_cloud(self, topic: str, msg: PointCloud2):
        self.clouds[topic] = (
            msg.header.frame_id,
            [f.name for f in msg.fields],
            msg.width,
            msg.height,
        )


def main():
    rclpy.init()
    node = Probe()
    end = time.time() + 8.0
    while time.time() < end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.2)
    print("TF frames:", sorted(node.frames) if node.frames else "(none received)")
    print("TF tree edges (parent -> child):")
    if not node.edges:
        print("  (none)")
    for child, parent in sorted(node.edges.items()):
        print(f"  {parent} -> {child}")
    print("Point clouds:")
    for topic in CLOUDS:
        if topic in node.clouds:
            frame, fields, w, h = node.clouds[topic]
            print(f"  {topic}")
            print(f"    frame_id={frame}  size={w}x{h}  fields={fields}")
        else:
            print(f"  {topic}: (no message)")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
