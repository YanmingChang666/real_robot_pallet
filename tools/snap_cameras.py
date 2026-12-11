#!/usr/bin/env python3
"""Save photos from the two cameras drawn in tile_view_real RViz.

    D435 (head)            /camera/camera/color/image_raw
    Chassis camera_front   /driver/camera/camera_front/image/Data

Both topics are sensor_msgs/Image, the same ones the RViz Image displays use.
RealSense publishes reliable images; a best-effort-only subscriber is handed
one frame and then nothing. The chassis camera is best-effort, and a
reliable-only subscriber never connects. Each subscription follows the
publisher's reliability.

    source tools/ros_env_real.sh
    tools/snap_cameras.sh
    tools/snap_cameras.sh --count 5 --period 0.5
    tools/snap_cameras.sh --serve
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("需要 python3-opencv 和 numpy。可执行: sudo apt install python3-opencv")

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger


CAMERAS = (
    ("d435", "/camera/camera/color/image_raw"),
    ("camera_front", "/driver/camera/camera_front/image/Data"),
)

# Bytes per pixel before color conversion. Bayer and mono stay 1 channel.
_CHANNELS = {
    "mono8": 1,
    "8uc1": 1,
    "rgb8": 3,
    "bgr8": 3,
    "rgba8": 4,
    "bgra8": 4,
    "yuv422": 2,
    "uyvy": 2,
    "yuv422_uyvy": 2,
    "yuyv": 2,
    "yuv422_yuy2": 2,
    "bayer_rggb8": 1,
    "bayer_bggr8": 1,
    "bayer_gbrg8": 1,
    "bayer_grbg8": 1,
}

_COLOR = {
    "mono8": cv2.COLOR_GRAY2BGR,
    "8uc1": cv2.COLOR_GRAY2BGR,
    "rgb8": cv2.COLOR_RGB2BGR,
    "rgba8": cv2.COLOR_RGBA2BGR,
    "bgra8": cv2.COLOR_BGRA2BGR,
    "yuv422": cv2.COLOR_YUV2BGR_UYVY,
    "uyvy": cv2.COLOR_YUV2BGR_UYVY,
    "yuv422_uyvy": cv2.COLOR_YUV2BGR_UYVY,
    "yuyv": cv2.COLOR_YUV2BGR_YUY2,
    "yuv422_yuy2": cv2.COLOR_YUV2BGR_YUY2,
    "bayer_rggb8": cv2.COLOR_BAYER_RG2BGR,
    "bayer_bggr8": cv2.COLOR_BAYER_BG2BGR,
    "bayer_gbrg8": cv2.COLOR_BAYER_GB2BGR,
    "bayer_grbg8": cv2.COLOR_BAYER_GR2BGR,
}


def image_to_bgr(msg: Image):
    """Return a BGR uint8 image, or (None, reason) when the encoding is unusable."""
    encoding = (msg.encoding or "").lower()
    if msg.height <= 0 or msg.width <= 0:
        return None, f"空图 {msg.width}x{msg.height}"
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding in ("jpeg", "jpg", "compressed"):
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            return None, f"jpeg 解码失败 ({msg.encoding})"
        return image, None
    channels = _CHANNELS.get(encoding)
    if channels is None:
        return None, f"不认识的编码 {msg.encoding}"
    row_bytes = msg.width * channels
    if msg.step < row_bytes:
        return None, f"step {msg.step} 小于一行 {row_bytes} 字节 ({msg.encoding})"
    need = msg.height * msg.step
    if raw.size < need:
        return None, f"数据不够 {raw.size} < {need} ({msg.encoding})"
    plane = np.ascontiguousarray(raw[:need].reshape(msg.height, msg.step)[:, :row_bytes])
    image = plane.reshape(msg.height, msg.width) if channels == 1 else plane.reshape(msg.height, msg.width, channels)
    code = _COLOR.get(encoding)
    if code is None:
        # bgr8 is a view into the ROS buffer. Copy before the message is freed.
        return np.ascontiguousarray(image), None
    return cv2.cvtColor(image, code), None


def _frame_token(msg: Image):
    """Identity of one delivery. Both QoS subscriptions can hand us the same frame."""
    raw = msg.data
    size = len(raw)
    if size > 128:
        sample = bytes(raw[:64]) + bytes(raw[-64:])
    else:
        sample = bytes(raw)
    return (msg.header.stamp.sec, msg.header.stamp.nanosec, size, sample)


def _qos(reliable: bool) -> QoSProfile:
    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
    )


class SnapCameras(Node):
    def __init__(self, names: list[str]):
        super().__init__("snap_cameras")
        self.lock = threading.Lock()
        self.latest: dict[str, dict] = {}
        self.seq: dict[str, int] = {name: 0 for name in names}
        self.tokens: dict[str, tuple] = {}
        self._warned: set[str] = set()
        self._names = list(names)
        self._subscribed: set[str] = set()

    def bind(self, wait: float = 2.0) -> None:
        """Subscribe with the publisher's reliability.

        A reliable subscription prints a hard warning and receives nothing from
        the best-effort chassis camera. A best-effort-only subscription is
        handed one RealSense frame and then goes silent. Match each publisher.
        """
        topics = dict(CAMERAS)
        deadline = time.monotonic() + wait
        pending = set(self._names)
        while pending and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            for name in list(pending):
                infos = self.get_publishers_info_by_topic(topics[name])
                if not infos:
                    continue
                self._subscribe_matching(name, topics[name], infos)
                pending.discard(name)
        for name in pending:
            # Graph has no publisher yet. Listen both ways so a late camera still lands.
            topic = topics[name]
            self._add_sub(name, topic, True)
            self._add_sub(name, topic, False)
            self.get_logger().info(f"订阅 {name}: {topic}（还没看到发布端，可靠和尽力都听）")

    def _subscribe_matching(self, name: str, topic: str, infos) -> None:
        kinds = {info.qos_profile.reliability for info in infos}
        reliable = ReliabilityPolicy.RELIABLE in kinds
        best = ReliabilityPolicy.BEST_EFFORT in kinds or ReliabilityPolicy.SYSTEM_DEFAULT in kinds
        if not reliable and not best:
            reliable = best = True
        if reliable:
            self._add_sub(name, topic, True)
        if best:
            self._add_sub(name, topic, False)
        how = "+".join([w for w, on in (("reliable", reliable), ("best_effort", best)) if on])
        self.get_logger().info(f"订阅 {name}: {topic} ({how})")

    def _add_sub(self, name: str, topic: str, reliable: bool) -> None:
        key = f"{name}:{reliable}"
        if key in self._subscribed:
            return
        self._subscribed.add(key)
        self.create_subscription(Image, topic, lambda msg, n=name: self._on_image(n, msg), _qos(reliable))

    def _on_image(self, name: str, msg: Image):
        token = _frame_token(msg)
        with self.lock:
            if self.tokens.get(name) == token:
                return
        image, reason = image_to_bgr(msg)
        if image is None:
            if name not in self._warned:
                self._warned.add(name)
                self.get_logger().error(f"{name}: {reason}")
            return
        stamp = f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
        with self.lock:
            if self.tokens.get(name) == token:
                return
            self.tokens[name] = token
            self.seq[name] += 1
            self.latest[name] = {
                "image": image,
                "encoding": msg.encoding,
                "stamp": stamp,
                "frame_id": msg.header.frame_id,
                "topic": dict(CAMERAS)[name],
                "seq": self.seq[name],
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
            }

    def ready(self, names: list[str], after: dict[str, int]) -> bool:
        with self.lock:
            return all(name in self.latest and self.latest[name]["seq"] > after.get(name, 0) for name in names)

    def snapshot(self, names: list[str]) -> tuple[dict[str, dict], dict[str, int]]:
        with self.lock:
            frames = {name: dict(self.latest[name]) for name in names if name in self.latest}
            seqs = {name: self.latest[name]["seq"] for name in frames}
        for frame in frames.values():
            frame["image"] = frame["image"].copy()
        return frames, seqs


def save_frames(out_root: Path, frames: dict[str, dict], jpeg_quality: int, png: bool) -> Path:
    folder = out_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ".png" if png else ".jpg"
    info = {}
    for name, frame in frames.items():
        path = folder / f"{name}{suffix}"
        if png:
            ok = cv2.imwrite(str(path), frame["image"])
        else:
            ok = cv2.imwrite(str(path), frame["image"], [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError(f"写文件失败: {path}")
        info[name] = {
            "file": path.name,
            "topic": frame["topic"],
            "encoding": frame["encoding"],
            "stamp": frame["stamp"],
            "frame_id": frame["frame_id"],
            "width": frame["width"],
            "height": frame["height"],
        }
        print(f"  {path}  {frame['width']}x{frame['height']} {frame['encoding']}  stamp {frame['stamp']}")
    (folder / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    return folder


def _spin_until(node: SnapCameras, names: list[str], after: dict[str, int], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    announced: set[str] = set()
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
        with node.lock:
            fresh = [n for n in names if n in node.latest and node.latest[n]["seq"] > after.get(n, 0)]
            view = {n: dict(node.latest[n]) for n in fresh}
        for name in fresh:
            if name in announced:
                continue
            announced.add(name)
            frame = view[name]
            print(f"收到 {name}: {frame['width']}x{frame['height']} {frame['encoding']}  {frame['topic']}")
        if len(fresh) == len(names):
            return True
    missing = [n for n in names if n not in announced]
    if missing:
        topics = dict(CAMERAS)
        print("超时，还没有图像: " + ", ".join(f"{n} ({topics[n]})" for n in missing), file=sys.stderr)
        print("检查: ros2 topic hz <话题> ；相机节点是否已 source tools/ros_env_real.sh", file=sys.stderr)
    return False


def _wait_until(node: SnapCameras, when: float):
    while rclpy.ok() and time.monotonic() < when:
        rclpy.spin_once(node, timeout_sec=0.1)


def main():
    known = ", ".join(name for name, _ in CAMERAS)
    parser = argparse.ArgumentParser(description="给 tile_view_real 里的两路相机拍照")
    parser.add_argument("--out", default="", help="输出目录，默认 <工程>/snaps")
    parser.add_argument("--timeout", type=float, default=10.0, help="等待每一轮图像的秒数")
    parser.add_argument("--count", type=int, default=1, help="连拍张数（每路相机各这么多张）")
    parser.add_argument("--period", type=float, default=0.0, help="连拍最小间隔，秒")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 质量 1-100")
    parser.add_argument("--png", action="store_true", help="存 PNG 而不是 JPEG")
    parser.add_argument("--camera", action="append", default=[], help=f"只拍这一路，可重复。可选: {known}")
    parser.add_argument("--serve", action="store_true", help="常驻，用 /snap_cameras/capture 触发拍照")
    args = parser.parse_args()

    names = args.camera or [name for name, _ in CAMERAS]
    unknown = [name for name in names if name not in dict(CAMERAS)]
    if unknown:
        sys.exit(f"未知相机 {unknown}。可选: {known}")
    if args.count < 1:
        sys.exit("--count 至少为 1")

    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).expanduser() if args.out else root / "snaps"
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = SnapCameras(names)
    node.bind()
    try:
        if args.serve:
            def _trigger(_request, response):
                frames, _seqs = node.snapshot(names)
                missing = [name for name in names if name not in frames]
                if missing:
                    response.success = False
                    response.message = "还没有图像: " + ", ".join(missing)
                    return response
                folder = save_frames(out, frames, args.quality, args.png)
                response.success = True
                response.message = str(folder)
                return response

            node.create_service(Trigger, "/snap_cameras/capture", _trigger)
            print("拍照服务已就绪。另开终端执行:")
            print("  source tools/ros_env_real.sh")
            print("  ros2 service call /snap_cameras/capture std_srvs/srv/Trigger {}")
            print(f"照片目录: {out}")
            rclpy.spin(node)
            return

        after: dict[str, int] = {}
        not_before = 0.0
        for index in range(args.count):
            if args.count > 1:
                print(f"第 {index + 1}/{args.count} 张")
            if not _spin_until(node, names, after, args.timeout):
                sys.exit(1)
            _wait_until(node, not_before)
            frames, after = node.snapshot(names)
            if len(frames) != len(names):
                print("存图前图像被清掉了", file=sys.stderr)
                sys.exit(1)
            folder = save_frames(out, frames, args.quality, args.png)
            print(f"已保存 {folder}")
            not_before = time.monotonic() + max(0.0, args.period)
    except KeyboardInterrupt:
        print("已停止")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
