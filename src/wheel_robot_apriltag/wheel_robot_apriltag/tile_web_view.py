"""Browser view of the real-robot scene: the RViz content of tile_view_real, on any device.

Open ``http://<robot-ip>:8080/`` on a phone, tablet or laptop on the robot's
network. No RViz, no display, nothing to install on the viewing device, and no
internet needed: the page is one self-contained HTML file served by this node.

What it shows (the displays of ``config/tile_view_real.rviz``)
    /apriltag/cell           tiles + names, pallet, slots, stops
    /apriltag/tags           every printed tag in the map
    /apriltag/seen           camera -> tag lines: green used, orange refused, blue pallet
    /apriltag/robot          chassis footprint, camera fields of view
    robot model              URDF link skeleton from TF (when ``urdf_path`` is set)
    /apriltag/odom           chassis estimate with its 3-sigma ellipse
    /apriltag/tag_fix        last tag-only fix
    /apriltag/wheel_tracks   planned wheel tracks (red = on paper)
    /apriltag/trail, /apriltag/path, /apriltag/goal
    camera images            MJPEG, encoded only while a page is watching
    status                   pose, tile, sigma, fix age, seen tags, nav events, joints

How it works
    Markers are kept in their own frames and re-placed in ``world`` with the
    latest TF on every tick (like RViz with a ``world`` fixed frame), turned
    into a few primitives (lines, prisms, arrows, text) and pushed to the page
    over Server-Sent Events. A layer is only resent when it changed. Uses only
    the Python standard library for HTTP; OpenCV for the JPEG frames.

Read-only: the page cannot send goals or move anything.

    ros2 run wheel_robot_apriltag apriltag_tile_web_view --ros-args -p map_path:=... -p port:=8080
    tools/tile_view_real.sh rviz:=false web:=true      # with the marker nodes, no RViz
"""

import json
import math
import select
import socket
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

# ---------------------------------------------------------------------------
# Geometry: pure functions, no ROS state (tested in test/test_web_view.py).


def quat_matrix(x, y, z, w):
    """3x3 rotation of a quaternion (normalised here; a zero quaternion is identity)."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_matrix(position, orientation):
    """4x4 of a geometry_msgs Pose-like (position.x.., orientation.x..)."""
    T = np.eye(4)
    T[:3, :3] = quat_matrix(orientation.x, orientation.y, orientation.z, orientation.w)
    T[:3, 3] = (position.x, position.y, position.z)
    return T


def _r(v):
    return round(float(v), 3)


def _p(T, xyz):
    """Point ``xyz`` through 4x4 ``T``, rounded for the wire."""
    v = T[:3, :3] @ np.asarray(xyz, float) + T[:3, 3]
    return [_r(v[0]), _r(v[1]), _r(v[2])]


def _rgba(c):
    return [round(float(c.r), 3), round(float(c.g), 3), round(float(c.b), 3), round(float(c.a), 3)]


def _ring(T, rx, ry, z, n):
    return [_p(T, (rx * math.cos(2 * math.pi * k / n), ry * math.sin(2 * math.pi * k / n), z)) for k in range(n)]


def marker_primitives(marker, world_T_frame):
    """Primitives of one Marker in world coordinates, or [] for types this view skips.

    ``{"t": "line", "p": [[x,y,z], ...], "seg": bool, "w": width, "c": rgba}``
        LINE_STRIP (seg false) or LINE_LIST (seg true: point pairs).
    ``{"t": "prism", "b": ring, "u": ring, "c": rgba}``
        CUBE (4-corner rings) and CYLINDER (16-point rings): bottom and top faces.
    ``{"t": "arrow", "a": tail, "b": head, "w": shaft width, "h": head width, "c": rgba}``
    ``{"t": "text", "p": [x,y,z], "s": height, "txt": str, "c": rgba}``
    """
    T = world_T_frame @ pose_matrix(marker.pose.position, marker.pose.orientation)
    s = marker.scale
    color = _rgba(marker.color)
    kind = marker.type
    if kind in (Marker.LINE_STRIP, Marker.LINE_LIST):
        points = [_p(T, (q.x, q.y, q.z)) for q in marker.points]
        if len(points) < 2:
            return []
        if marker.colors and len(marker.colors) == len(marker.points):
            color = _rgba(marker.colors[0])
        return [{"t": "line", "p": points, "seg": kind == Marker.LINE_LIST, "w": _r(s.x), "c": color}]
    if kind == Marker.CUBE:
        hx, hy, hz = s.x / 2.0, s.y / 2.0, s.z / 2.0
        corners = ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))
        return [{"t": "prism", "b": [_p(T, (x, y, -hz)) for x, y in corners],
                 "u": [_p(T, (x, y, hz)) for x, y in corners], "c": color}]
    if kind == Marker.CYLINDER:
        return [{"t": "prism", "b": _ring(T, s.x / 2.0, s.y / 2.0, -s.z / 2.0, 16),
                 "u": _ring(T, s.x / 2.0, s.y / 2.0, s.z / 2.0, 16), "c": color}]
    if kind == Marker.ARROW:
        if len(marker.points) >= 2:
            a, b = marker.points[0], marker.points[1]
            return [{"t": "arrow", "a": _p(T, (a.x, a.y, a.z)), "b": _p(T, (b.x, b.y, b.z)),
                     "w": _r(s.x), "h": _r(s.y), "c": color}]
        return [{"t": "arrow", "a": _p(T, (0, 0, 0)), "b": _p(T, (s.x, 0, 0)),
                 "w": _r(s.y), "h": _r(2 * s.y), "c": color}]
    if kind == Marker.TEXT_VIEW_FACING:
        return [{"t": "text", "p": _p(T, (0, 0, 0)), "s": _r(s.z), "txt": marker.text, "c": color}]
    if kind in (Marker.SPHERE,):
        return [{"t": "prism", "b": _ring(T, s.x / 2.0, s.y / 2.0, 0.0, 12),
                 "u": _ring(T, s.x / 2.0, s.y / 2.0, 0.0, 12), "c": color}]
    return []


def pose_arrow(T, length, color, width=0.03):
    """Arrow along the x axis of the 4x4 pose ``T``."""
    return {"t": "arrow", "a": _p(T, (0, 0, 0)), "b": _p(T, (length, 0, 0)), "w": width, "h": 2.5 * width, "c": color}


def sigma_ellipse(T, cov, k=3.0, z=0.003, color=(1.0, 0.9, 0.2, 0.9)):
    """k-sigma xy ellipse of a 6x6 covariance (row-major list), centred on pose ``T``, as a line."""
    c = np.array([[cov[0], cov[1]], [cov[6], cov[7]]], float)
    if not np.all(np.isfinite(c)) or c[0, 0] <= 0 or c[1, 1] <= 0:
        return None
    vals, vecs = np.linalg.eigh(c)
    vals = np.maximum(vals, 0.0)
    centre = T[:3, 3]
    points = []
    for i in range(33):
        a = 2 * math.pi * i / 32
        d = vecs @ (k * np.sqrt(vals) * np.array([math.cos(a), math.sin(a)]))
        points.append([_r(centre[0] + d[0]), _r(centre[1] + d[1]), _r(centre[2] + z)])
    return {"t": "line", "p": points, "seg": False, "w": 0.01, "c": list(color)}


def urdf_tree(urdf_path):
    """``[(parent_link, child_link)]`` of every joint in a URDF file ([] when unreadable)."""
    if not urdf_path:
        return []
    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError):
        return []
    pairs = []
    for joint in root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is not None and child is not None:
            pairs.append((parent.attrib.get("link"), child.attrib.get("link")))
    return [(p, c) for p, c in pairs if p and c]


def rpy_matrix(roll, pitch, yaw):
    """3x3 rotation of fixed-axis roll/pitch/yaw (URDF origin rpy)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def resolve_mesh_path(filename, urdf_path):
    """A URDF mesh ``filename`` (``package://``, ``file://``, absolute or relative) as an existing Path, or None."""
    if not filename:
        return None
    if filename.startswith("package://"):
        pkg, _, tail = filename[len("package://"):].partition("/")
        try:
            from ament_index_python.packages import get_package_share_directory

            path = Path(get_package_share_directory(pkg)) / tail
        except Exception:  # package not found / not a ROS environment
            return None
        return path if path.exists() else None
    if filename.startswith("file://"):
        filename = filename[len("file://"):]
    path = Path(filename)
    if not path.is_absolute() and urdf_path:
        path = Path(urdf_path).resolve().parent / filename
    return path if path.exists() else None


def load_stl(path):
    """``(verts (N,3) float, faces (M,3) int)`` of a binary or ASCII STL file, or None if unreadable."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if len(data) >= 84:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if n > 0 and len(data) == 84 + 50 * n:  # binary: 80-byte header, u32 count, 50 bytes/triangle
            dt = np.dtype([("nrm", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            verts = np.frombuffer(data, dt, n, 84)["v"].reshape(-1, 3).astype(np.float64)
            return verts, np.arange(3 * n, dtype=np.int64).reshape(n, 3)
    try:  # ASCII fallback
        pts = [
            tuple(float(v) for v in line.split()[1:4])
            for line in data.decode("ascii", "ignore").splitlines()
            if line.strip().startswith("vertex") and len(line.split()) >= 4
        ]
    except ValueError:
        return None
    if len(pts) < 3:
        return None
    m = (len(pts) // 3) * 3
    return np.asarray(pts[:m], float), np.arange(m, dtype=np.int64).reshape(-1, 3)


def _cluster(verts, faces, lo, size, g):
    """Merge vertices that fall in the same cell of a ``g``-per-axis grid; drop degenerate faces."""
    idx = np.clip(((verts - lo) / (size / g)).astype(np.int64), 0, g - 1)
    key = (idx[:, 0] * g + idx[:, 1]) * g + idx[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    rep = np.zeros((len(uniq), 3))
    np.add.at(rep, inv, verts)
    rep /= np.bincount(inv, minlength=len(uniq))[:, None]
    nf = inv[faces]
    good = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    return rep, nf[good]


def decimate_mesh(verts, faces, max_tris):
    """Reduce ``(verts, faces)`` to about ``max_tris`` triangles by vertex clustering (the finest grid within budget)."""
    uniq, inv = np.unique(np.round(verts, 6), axis=0, return_inverse=True)  # weld exact duplicates (STL repeats every vertex)
    nf = inv[faces]
    faces = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
    verts = uniq
    if max_tris <= 0 or len(faces) <= max_tris:
        return verts, faces
    lo = verts.min(0)
    size = np.maximum(verts.max(0) - lo, 1e-6)
    chosen = None
    for g in (2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 32, 40, 50):
        rep, nf = _cluster(verts, faces, lo, size, g)
        if len(nf) <= max_tris or chosen is None:
            chosen = (rep, nf)
        if len(nf) >= max_tris:
            break
    return chosen


def urdf_visual_meshes(urdf_path, max_tris=160, default_color=(0.8, 0.8, 0.85, 1.0)):
    """``{link_name: [(verts (N,3), faces (list of [i,j,k]), rgba)]}`` from a URDF's ``<visual>`` meshes.

    Vertices are in link coordinates (the visual origin baked in) and decimated to about
    ``max_tris`` triangles each. Empty when the URDF has no mesh visuals that can be loaded
    (no file, an unresolvable ``package://``, or no ROS environment to resolve it)."""
    if not urdf_path:
        return {}
    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError):
        return {}
    out = {}
    for link in root.findall("link"):
        name = link.attrib.get("name")
        geoms = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            path = resolve_mesh_path(mesh.attrib.get("filename", ""), urdf_path)
            loaded = load_stl(path) if path is not None else None
            if loaded is None:
                continue
            verts, faces = loaded
            scale = mesh.attrib.get("scale")
            if scale:
                values = [float(v) for v in scale.split()]
                if len(values) == 3:
                    verts = verts * np.asarray(values)
            origin = visual.find("origin")
            if origin is not None:
                xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()]
                rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()]
                verts = verts @ rpy_matrix(*rpy).T + np.asarray(xyz)
            verts, faces = decimate_mesh(verts, faces, max_tris)
            color = default_color
            rgba = visual.find("material/color")
            if rgba is not None and rgba.attrib.get("rgba"):
                values = [float(v) for v in rgba.attrib["rgba"].split()]
                if len(values) == 4:
                    color = tuple(values)
            geoms.append((verts, faces.tolist(), list(color)))
        if name and geoms:
            out[name] = geoms
    return out


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


# ---------------------------------------------------------------------------
# Layers

LAYERS = [
    # key, label, kind, topic (or None)
    ("cell", "Cell (tiles, pallet, slots, stops)", "markers", "/apriltag/cell"),
    ("tags", "Printed tags", "markers", "/apriltag/tags"),
    ("seen", "Seen tags (green used, orange refused, blue pallet)", "markers", "/apriltag/seen"),
    ("robot", "Chassis footprint + camera views", "markers", "/apriltag/robot"),
    ("model", "Robot model", "model", None),
    ("tracks", "Wheel tracks (planned; red = on paper)", "markers", "/apriltag/wheel_tracks"),
    ("trail", "Driven trail", "path", "/apriltag/trail"),
    ("path", "Planned route", "path", "/apriltag/path"),
    ("goal", "Goal", "pose", "/apriltag/goal"),
    ("tag_fix", "Last tag fix (tags only)", "fix", "/apriltag/tag_fix"),
    ("odom", "Chassis estimate (3-sigma)", "odom", "/apriltag/odom"),
]

# Seconds between resends of a layer that keeps changing (long paths are the heavy ones).
MIN_PERIOD = {"trail": 1.0, "tracks": 0.5, "cell": 1.0, "tags": 1.0}

PATH_COLORS = {"trail": [0.3, 0.8, 1.0, 0.9], "path": [0.2, 1.0, 0.4, 0.9]}


class Camera:
    """Latest frame of one image topic, JPEG-encoded on demand and shared by all viewers."""

    def __init__(self, key, label, topic):
        self.key, self.label, self.topic = key, label, topic
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.msg = None
        self.msg_seq = 0
        self.msg_time = 0.0
        self.jpeg = None
        self.jpeg_seq = -1
        self.viewers = 0
        self.last_viewer = 0.0
        self.subscription = None
        self.error = ""

    def put(self, msg):
        with self.cond:
            self.msg = msg
            self.msg_seq += 1
            self.msg_time = time.monotonic()
            self.cond.notify_all()

    def frame(self, after_seq, width, quality, timeout):
        """``(seq, jpeg)`` of a frame newer than ``after_seq``, or (after_seq, None) on timeout."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.msg_seq > after_seq, timeout=timeout):
                return after_seq, None
            msg, seq = self.msg, self.msg_seq
            if self.jpeg_seq == seq:
                return seq, self.jpeg
        jpeg = encode_jpeg(msg, width, quality)
        with self.cond:
            if jpeg is not None and seq >= self.jpeg_seq:
                self.jpeg, self.jpeg_seq = jpeg, seq
        return seq, jpeg


_BRIDGE = None


def encode_jpeg(msg, width, quality):
    """JPEG bytes of a sensor_msgs Image or CompressedImage, scaled down to ``width`` px."""
    import cv2

    global _BRIDGE
    try:
        if isinstance(msg, CompressedImage):
            image = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            if _BRIDGE is None:
                from cv_bridge import CvBridge

                _BRIDGE = CvBridge()
            image = _BRIDGE.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    except Exception:  # unusual encodings: skip the frame, keep the stream
        return None
    if image is None:
        return None
    h, w = image.shape[:2]
    if width > 0 and w > width:
        image = cv2.resize(image, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


class TileWebView(Node):
    def __init__(self):
        super().__init__("apriltag_tile_web_view")
        p = self.declare_parameter
        p("port", 8080)
        p("bind", "0.0.0.0")
        p("rate", 5.0)
        p("world_frame", "world")
        p("base_frame", "base_link")
        p("map_path", "")
        p("urdf_path", "")
        # Robot model: shaded solid from the URDF's visual meshes, or just the link skeleton.
        p("model_meshes", True)
        p("model_max_tris", 160)  # per link, after vertex-cluster decimation
        p("d435_image", "/camera/camera/color/image_raw")
        p("front_image", "/driver/camera/camera_front/image/Data")
        p("image_width", 640)
        p("image_fps", 5.0)
        p("jpeg_quality", 70)
        # As the RViz config: reliable, so large frames are not dropped piecemeal. Use
        # best_effort for a camera that publishes best-effort (the two do not match).
        p("image_reliability", "reliable")
        p("joint_states", "/joint_states")
        self.world = str(self.get_parameter("world_frame").value)
        self.base = str(self.get_parameter("base_frame").value)

        from tf2_ros import Buffer, TransformListener

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.tile_map = None
        map_path = str(self.get_parameter("map_path").value).strip()
        if map_path:
            try:
                from wheel_robot_apriltag.tile_map import TileMap

                self.tile_map = TileMap(map_path)
            except Exception as error:  # the view still works without tile names
                self.get_logger().warn(f"map {map_path} not loaded ({error}): no tile names")

        urdf_path = str(self.get_parameter("urdf_path").value).strip()
        self.tree = urdf_tree(urdf_path)
        # Visual meshes (preferred): a shaded solid. Falls back to the skeleton when none load.
        self.model_meshes = {}
        if bool(self.get_parameter("model_meshes").value):
            try:
                self.model_meshes = urdf_visual_meshes(urdf_path, int(self.get_parameter("model_max_tris").value))
            except Exception as error:  # a malformed mesh should not stop the view
                self.get_logger().warn(f"robot model meshes not loaded ({error}): link skeleton only")
        if self.model_meshes:
            tris = sum(len(f) for geoms in self.model_meshes.values() for _v, f, _c in geoms)
            self.get_logger().info(f"robot model: {len(self.model_meshes)} links, {tris} triangles")
        self._model_on = bool(self.tree or self.model_meshes)

        # Raw ROS inputs, written by callbacks (executor thread), read by the tick.
        self.markers = {key: {} for key, _l, kind, _t in LAYERS if kind == "markers"}
        self.inputs = {}
        self.status = {"localizer": None, "nav_events": [], "joints": {}, "fix_time": None, "odom_time": None}

        for key, _label, kind, topic in LAYERS:
            if kind == "markers":
                self.create_subscription(MarkerArray, topic, lambda m, k=key: self._on_markers(k, m), 10)
            elif kind == "path":
                self.create_subscription(PathMsg, topic, lambda m, k=key: self._on_input(k, m), 10)
            elif kind == "pose":
                self.create_subscription(PoseStamped, topic, lambda m, k=key: self._on_input(k, m), 10)
            elif kind == "fix":
                self.create_subscription(PoseWithCovarianceStamped, topic, self._on_fix, 10)
            elif kind == "odom":
                self.create_subscription(Odometry, topic, self._on_odom, 10)
        self.create_subscription(String, "/apriltag/status", self._on_loc_status, 10)
        self.create_subscription(String, "/apriltag/nav_status", self._on_nav_status, 10)
        self.create_subscription(JointState, str(self.get_parameter("joint_states").value), self._on_joints, 10)

        self.cameras = {}
        for key, label, param in (("d435", "Head D435", "d435_image"), ("front", "Chassis camera_front", "front_image")):
            topic = str(self.get_parameter(param).value).strip()
            if topic and topic.lower() != "none":
                self.cameras[key] = Camera(key, label, topic)

        # Shared output: per layer JSON text + version, status JSON; guarded by `cond`.
        self.cond = threading.Condition()
        self.layer_json = {}
        self.layer_version = {}
        self.layer_sent_at = {}
        self.status_json = "{}"
        self.tick_seq = 0

        self.create_timer(1.0 / max(0.5, float(self.get_parameter("rate").value)), self._tick)
        self.create_timer(1.0, self._manage_cameras)
        self._start_http()

    # -- inputs -----------------------------------------------------------------

    def _on_markers(self, key, array):
        now = time.monotonic()
        store = self.markers[key]
        for m in array.markers:
            if m.action == Marker.DELETEALL:
                store.clear()
            elif m.action == Marker.DELETE:
                store.pop((m.ns, m.id), None)
            else:
                life = m.lifetime.sec + m.lifetime.nanosec * 1e-9
                store[(m.ns, m.id)] = (m, now + life if life > 0 else None)

    def _on_input(self, key, msg):
        self.inputs[key] = msg

    def _on_fix(self, msg):
        self.inputs["tag_fix"] = msg
        self.status["fix_time"] = time.monotonic()

    def _on_odom(self, msg):
        self.inputs["odom"] = msg
        self.status["odom_time"] = time.monotonic()

    def _on_loc_status(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(data, dict):
            data["_time"] = time.monotonic()
            self.status["localizer"] = data

    def _on_nav_status(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            data = {"event": "text", "text": msg.data}
        if not isinstance(data, dict):
            return
        data["_wall"] = time.time()
        events = self.status["nav_events"]
        events.append(data)
        del events[:-20]

    def _on_joints(self, msg):
        joints = self.status["joints"]
        for name, value in zip(msg.name, msg.position):
            joints[name] = float(value)

    # -- TF ---------------------------------------------------------------------

    def _world_T(self, frame, cache):
        frame = frame.lstrip("/") or self.world
        if frame in cache:
            return cache[frame]
        T = None
        if frame == self.world:
            T = np.eye(4)
        else:
            try:
                tf = self.tf_buffer.lookup_transform(self.world, frame, Time())
                T = pose_matrix(tf.transform.translation, tf.transform.rotation)
            except Exception:
                T = None
        cache[frame] = T
        return T

    # -- tick: ROS data -> JSON layers --------------------------------------------

    def _layer_items(self, key, kind, cache):
        items = []
        if kind == "markers":
            now = time.monotonic()
            store = self.markers[key]
            for k, (m, expiry) in list(store.items()):
                if expiry is not None and now > expiry:
                    store.pop(k, None)
                    continue
                T = self._world_T(m.header.frame_id, cache)
                if T is not None:
                    items += marker_primitives(m, T)
        elif kind == "path":
            msg = self.inputs.get(key)
            if msg is not None and len(msg.poses) >= 2:
                T = self._world_T(msg.header.frame_id, cache)
                if T is not None:
                    pts = [_p(T, (q.pose.position.x, q.pose.position.y, q.pose.position.z + 0.005)) for q in msg.poses]
                    items.append({"t": "line", "p": pts, "seg": False, "w": 0.02, "c": PATH_COLORS[key]})
        elif kind == "pose":
            msg = self.inputs.get(key)
            if msg is not None:
                T = self._world_T(msg.header.frame_id, cache)
                if T is not None:
                    items.append(pose_arrow(T @ pose_matrix(msg.pose.position, msg.pose.orientation), 0.35,
                                            [1.0, 0.2, 0.9, 1.0], 0.04))
        elif kind == "fix":
            msg = self.inputs.get(key)
            if msg is not None:
                T = self._world_T(msg.header.frame_id, cache)
                if T is not None:
                    P = T @ pose_matrix(msg.pose.pose.position, msg.pose.pose.orientation)
                    items.append(pose_arrow(P, 0.25, [1.0, 0.5, 0.1, 0.9], 0.025))
                    ellipse = sigma_ellipse(P, msg.pose.covariance, color=(1.0, 0.5, 0.1, 0.8))
                    if ellipse:
                        items.append(ellipse)
        elif kind == "odom":
            msg = self.inputs.get(key)
            if msg is not None:
                T = self._world_T(msg.header.frame_id, cache)
                if T is not None:
                    P = T @ pose_matrix(msg.pose.pose.position, msg.pose.pose.orientation)
                    items.append(pose_arrow(P, 0.3, [1.0, 0.1, 0.1, 1.0], 0.03))
                    ellipse = sigma_ellipse(P, msg.pose.covariance)
                    if ellipse:
                        items.append(ellipse)
        elif kind == "model":
            if self.model_meshes:
                for link, geoms in self.model_meshes.items():
                    T = self._world_T(link, cache)
                    if T is None:
                        continue
                    R, t = T[:3, :3], T[:3, 3]
                    for verts, faces, color in geoms:
                        world = np.round(verts @ R.T + t, 3)
                        items.append({"t": "mesh", "v": world.tolist(), "f": faces, "c": color})
            else:
                pts = []
                for parent, child in self.tree:
                    a, b = self._world_T(parent, cache), self._world_T(child, cache)
                    if a is not None and b is not None:
                        pts += [_p(a, (0, 0, 0)), _p(b, (0, 0, 0))]
                if pts:
                    items.append({"t": "line", "p": pts, "seg": True, "w": 0.02, "c": [0.85, 0.85, 0.9, 1.0]})
        return items

    def _tick(self):
        cache = {}
        now = time.monotonic()
        changed = {}
        for key, _label, kind, _topic in LAYERS:
            if kind == "model" and not self._model_on:
                continue
            text = json.dumps(self._layer_items(key, kind, cache), separators=(",", ":"))
            if text == self.layer_json.get(key):
                continue
            if now - self.layer_sent_at.get(key, -1e9) < MIN_PERIOD.get(key, 0.0):
                continue
            changed[key] = text
        status = self._build_status(cache, now)
        with self.cond:
            for key, text in changed.items():
                self.layer_json[key] = text
                self.layer_version[key] = self.layer_version.get(key, 0) + 1
                self.layer_sent_at[key] = now
            self.status_json = json.dumps(status, separators=(",", ":"))
            self.tick_seq += 1
            self.cond.notify_all()

    def _build_status(self, cache, now):
        out = {"time": time.time(), "world": self.world}
        T = self._world_T(self.base, cache)
        if T is not None:
            x, y, yaw = float(T[0, 3]), float(T[1, 3]), yaw_of(T)
            out["pose"] = {"x": round(x, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(yaw), 1)}
            if self.tile_map is not None:
                try:
                    out["pose"]["tile"] = self.tile_map.tile_name(x, y)
                except Exception:
                    pass
        odom = self.inputs.get("odom")
        if odom is not None:
            c = odom.pose.covariance
            out["sigma"] = {
                "xy_mm": round(1000 * math.sqrt(max(c[0], c[7], 0.0)), 1),
                "yaw_deg": round(math.degrees(math.sqrt(max(c[35], 0.0))), 2),
            }
        for name in ("fix_time", "odom_time"):
            t = self.status[name]
            out[name.replace("_time", "_age")] = None if t is None else round(now - t, 1)
        loc = self.status["localizer"]
        if loc is not None:
            loc = {k: v for k, v in loc.items() if k != "_time"}
            loc["age"] = round(now - self.status["localizer"]["_time"], 1)
        out["localizer"] = loc
        out["nav_events"] = self.status["nav_events"][-10:]
        out["joints"] = {k: round(v, 4) for k, v in self.status["joints"].items()}
        out["cameras"] = {
            key: {
                "label": cam.label,
                "topic": cam.topic,
                "age": None if not cam.msg_time else round(now - cam.msg_time, 1),
                "watched": cam.viewers > 0 or now - cam.last_viewer < 10.0,
            }
            for key, cam in self.cameras.items()
        }
        return out

    # -- cameras: subscribe only while someone watches ------------------------------

    def _manage_cameras(self):
        best_effort = str(self.get_parameter("image_reliability").value).strip().lower() == "best_effort"
        qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE,
        )
        now = time.monotonic()
        for cam in self.cameras.values():
            watched = cam.viewers > 0 or now - cam.last_viewer < 10.0
            if watched and cam.subscription is None:
                msg_type = CompressedImage if cam.topic.rstrip("/").endswith("compressed") else Image
                cam.subscription = self.create_subscription(msg_type, cam.topic, cam.put, qos)
                self.get_logger().info(f"camera {cam.key}: subscribed to {cam.topic}")
            elif not watched and cam.subscription is not None:
                self.destroy_subscription(cam.subscription)
                cam.subscription = None
                with cam.cond:
                    cam.msg, cam.msg_time = None, 0.0
                self.get_logger().info(f"camera {cam.key}: nobody watching, unsubscribed")

    # -- HTTP -------------------------------------------------------------------------

    def _start_http(self):
        port = int(self.get_parameter("port").value)
        bind = str(self.get_parameter("bind").value)
        page = _find_page()
        node = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # quiet: one line per request is noise here
                pass

            def do_GET(self):
                path, _, query = self.path.partition("?")
                args = parse_qs(query)
                try:
                    if path in ("/", "/index.html"):
                        self._send(200, "text/html; charset=utf-8", page.read_bytes())
                    elif path == "/events":
                        node._serve_events(self)
                    elif path == "/state.json":
                        self._send(200, "application/json", node._snapshot().encode())
                    elif path.startswith("/stream/") and path.endswith(".mjpg"):
                        node._serve_mjpeg(self, path[len("/stream/"):-len(".mjpg")])
                    elif path.startswith("/snapshot/") and path.endswith(".jpg"):
                        node._serve_snapshot(self, path[len("/snapshot/"):-len(".jpg")], args)
                    else:
                        self._send(404, "text/plain", b"not found")
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass

            def _send(self, code, ctype, body, headers=None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        try:
            self.httpd = Server((bind, port), Handler)
        except OSError as error:
            self.get_logger().fatal(
                f"cannot serve on {bind}:{port} ({error}). Another web view still running? "
                "Stop it (tools/real_run.sh stop) or pick another port (-p port:=...)."
            )
            raise SystemExit(1)
        threading.Thread(target=self.httpd.serve_forever, name="web_view_http", daemon=True).start()
        self.get_logger().info(f"web view on http://{bind}:{port}/ (page {page})")

    def _snapshot(self):
        with self.cond:
            layers = {k: json.loads(v) for k, v in self.layer_json.items()}
            return json.dumps({"status": json.loads(self.status_json), "layers": layers})

    def _serve_events(self, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Accel-Buffering", "no")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
        meta = {
            "layers": [{"key": k, "label": label} for k, label, kind, _t in LAYERS if kind != "model" or self._model_on],
            "cameras": [{"key": c.key, "label": c.label, "topic": c.topic} for c in self.cameras.values()],
            "image_fps": float(self.get_parameter("image_fps").value),
        }
        handler.wfile.write(f"event: meta\ndata: {json.dumps(meta)}\n\n".encode())
        sent = {}
        seq = -1
        while rclpy.ok():
            with self.cond:
                self.cond.wait_for(lambda: self.tick_seq != seq, timeout=5.0)
                seq = self.tick_seq
                fresh = {k: v for k, v in self.layer_json.items() if sent.get(k) != self.layer_version[k]}
                versions = {k: self.layer_version[k] for k in fresh}
                status = self.status_json
            chunks = []
            if fresh:
                body = "{" + ",".join(f"{json.dumps(k)}:{v}" for k, v in fresh.items()) + "}"
                chunks.append(f"event: layers\ndata: {body}\n\n")
            chunks.append(f"event: status\ndata: {status}\n\n")
            handler.wfile.write("".join(chunks).encode())
            handler.wfile.flush()
            sent.update(versions)

    def _serve_mjpeg(self, handler, key):
        cam = self.cameras.get(key)
        if cam is None:
            handler._send(404, "text/plain", b"no such camera")
            return
        width = int(self.get_parameter("image_width").value)
        quality = int(self.get_parameter("jpeg_quality").value)
        period = 1.0 / max(0.5, float(self.get_parameter("image_fps").value))
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
        with cam.lock:
            cam.viewers += 1
        try:
            seq = 0
            while rclpy.ok():
                started = time.monotonic()
                seq, jpeg = cam.frame(seq, width, quality, timeout=5.0)
                if jpeg is None and _client_gone(handler.connection):
                    break  # no frames to write, so a closed page would otherwise go unnoticed
                cam.last_viewer = time.monotonic()
                if jpeg is not None:
                    handler.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                    handler.wfile.flush()
                time.sleep(max(0.0, period - (time.monotonic() - started)))
        finally:
            with cam.lock:
                cam.viewers -= 1
                cam.last_viewer = time.monotonic()

    def _serve_snapshot(self, handler, key, args):
        """One JPEG. ``?after=N`` waits up to 2 s for a frame newer than N (the page's paced
        polling); the frame's number comes back in ``X-Frame-Seq``, its age in ``X-Frame-Age``."""
        cam = self.cameras.get(key)
        if cam is None:
            handler._send(404, "text/plain", b"no such camera")
            return
        cam.last_viewer = time.monotonic()  # keeps the subscription while a page polls
        try:
            after = max(0, int(args.get("after", ["0"])[0]))
        except ValueError:
            after = 0
        width, quality = int(self.get_parameter("image_width").value), int(self.get_parameter("jpeg_quality").value)
        seq, jpeg = cam.frame(after, width, quality, timeout=2.0)
        if jpeg is None and after:
            seq, jpeg = cam.frame(0, width, quality, timeout=0.0)  # nothing newer: the latest again
        if jpeg is None:
            handler._send(503, "text/plain", b"no frame yet", {"Retry-After": "1"})
            return
        age = time.monotonic() - cam.msg_time if cam.msg_time else -1.0
        handler._send(200, "image/jpeg", jpeg, {"X-Frame-Seq": str(seq), "X-Frame-Age": f"{age:.2f}"})

    def destroy_node(self):
        # Close the listening socket only: the request threads are daemons, and
        # httpd.shutdown() would wait on the serve loop, which a second Ctrl-C
        # (the launch forwards one, `real_run.sh stop` sends another) interrupts.
        httpd = getattr(self, "httpd", None)
        if httpd is not None:
            try:
                httpd.server_close()
            except OSError:
                pass
        super().destroy_node()


def _client_gone(conn):
    """True when the browser closed the connection (readable with nothing to read)."""
    try:
        readable, _w, _x = select.select([conn], [], [], 0)
        return bool(readable) and conn.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def _find_page():
    """web/tile_view.html: installed share first, else the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("wheel_robot_apriltag")) / "web" / "tile_view.html"
        if share.exists():
            return share
    except Exception:
        pass
    return Path(__file__).resolve().parents[1] / "web" / "tile_view.html"


def main(args=None):
    rclpy.init(args=args)
    node = TileWebView()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
