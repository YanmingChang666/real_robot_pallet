"""RViz view of the 1 x 1 tile cell: floor, pallet, slots, stops, cameras.

Publishes
* ``/apriltag/cell`` (``MarkerArray``, every 2 s): the 6 x 6 light-blue tiles
  with their names, the stand, the map's pallet and riser (``world``), the
  stacker stops as arrows, and the carton slots of the first ``slot_layers``
  layers with their numbers. Slots are in the ``pallet`` frame, so they sit on
  the measured pallet once ``apriltag_tile_localize`` has seen a pallet tag.
  With ``slot_file`` (a planner YAML: tools/plan_seven.py's
  ``seven_place_poses.yaml``, or a ``slots`` file of plan_ring8 / a
  ``seven_layerN`` file) the cartons of that plan are drawn instead of the
  11-per-layer pattern, numbered in placing order with their stop.
* ``/apriltag/robot`` (``MarkerArray``, every 2 s): the chassis footprint on
  ``base_link`` and each camera's field of view in its optical frame, so the
  robot and what its cameras cover show without any URDF.
* Static TF ``base_link`` -> ``d435_frame`` and ``front_frame`` (the cameras'
  optical frames from the tag map, the same poses the localizer uses; default
  ``d435_optical`` / ``front_cam_optical``, on the Linkhou robot the driver's
  ``camera_front``), and ``world`` -> ``pallet_map`` (where the map puts the pallet).
* With ``joint_relay``: ``joint_states_in`` (Isaac: ``/isaac_joint_states``,
  real robot: ``/joint_states`` from ``tools/w1_joint_bridge.sh``) re-stamped with this node's
  clock on ``/tile_view/joint_states``, for a ``robot_state_publisher``
  whose transforms must share a time base with the localizer's. With
  ``urdf_path``, joints the source does not publish (the wheels on the real
  robot) are added at 0 so the model is complete.
"""

import xml.etree.ElementTree as ET

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from wheel_robot_apriltag.tag_fusion import camera_in_base
from wheel_robot_apriltag.tile_map import COLUMNS, TileMap

BOX_HEIGHT = 0.10


def _quat(R):
    """(x, y, z, w) of a 3x3 rotation."""
    m = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return x, y, z, w


def _point(x, y, z):
    from geometry_msgs.msg import Point

    return Point(x=float(x), y=float(y), z=float(z))


def _movable_joints(urdf_path):
    """Non-fixed, non-mimic joints of a URDF file ([] without one)."""
    if not urdf_path:
        return []
    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError):
        return []
    return [
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib.get("type") not in ("fixed", None) and joint.find("mimic") is None
    ]


def slots_in_pallet_frame(cell, layers):
    """``[(index, layer, (x, y, z), (sx, sy, sz))]`` for the 11-per-layer pattern.

    ``eleven.py`` still lays the slots out in the 1200 x 1000 frame; the cell's
    ``shift_from_1200x1000`` puts that pallet's centre on the origin, which is
    the ``pallet`` frame here. Heights stand on this cell's riser.
    """
    from wheel_robot_stack import eleven

    shift = cell["shift_from_1200x1000"]
    top = float(cell["riser"]["top_z"])
    out = []
    for slot in eleven.all_slots():
        if slot.layer >= layers:
            continue
        size = eleven.box_size(slot)
        center = (slot.x + shift[0], slot.y + shift[1], top + (slot.layer + 0.5) * BOX_HEIGHT)
        out.append((slot.index, slot.layer, center, size))
    return out


def slots_from_file(path, cell, layers):
    """``[(label, layer index from 0, (x, y, z), (sx, sy, sz))]`` from a planner YAML, in placing order.

    The planners give carton centres in the map's world frame; the ``pallet``
    frame has its origin on the map's pallet centre.
    """
    import yaml

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    cx, cy = cell.get("pallet_center", (0.0, 0.0))
    top = float(cell["riser"]["top_z"])
    entries = data.get("boxes") or data.get("slots") or []
    out = []
    for n, entry in enumerate(entries, start=1):
        layer = int(entry.get("layer", data.get("layer", 1))) - 1
        if layer >= layers or "carton" not in entry:
            continue
        (x, y), size = entry["carton"]["centre"], entry["carton"]["size"]
        sz = float(size[2]) if len(size) > 2 else BOX_HEIGHT
        label = f"{n} {entry.get('park', '').replace('park_', '')}".strip()
        out.append((label, layer, (x - cx, y - cy, top + (layer + 0.5) * sz), (size[0], size[1], sz)))
    return out


class TileCellViz(Node):
    def __init__(self):
        super().__init__("apriltag_tile_cell_viz")
        self.declare_parameter("map_path", "")
        self.declare_parameter("slot_layers", 1)
        self.declare_parameter("slot_file", "")  # planner YAML; empty: the 11-per-layer pattern
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("pallet_frame", "pallet")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("joint_relay", True)
        self.declare_parameter("joint_states_in", "isaac_joint_states")
        self.declare_parameter("urdf_path", "")
        self.declare_parameter("d435_frame", "d435_optical")
        self.declare_parameter("front_frame", "front_cam_optical")
        self.declare_parameter("frustum_depth", 1.0)
        self.declare_parameter("wheel_contact", 0.05)
        self.declare_parameter("base_height", 0.040)  # base_link above the floor (as the localizer)
        self.declare_parameter("sheet_margin", 0.03)
        # False once the D435 is calibrated: the localizer then publishes the
        # moving base_link -> d435 (torso joints x mount) itself.
        self.declare_parameter("d435_static", True)
        path = str(self.get_parameter("map_path").value) or None
        self.map = TileMap(path)
        self.world = str(self.get_parameter("world_frame").value)
        self.pallet = str(self.get_parameter("pallet_frame").value)
        self.camera_frames = {
            "d435": str(self.get_parameter("d435_frame").value),
            "front_cam": str(self.get_parameter("front_frame").value),
        }
        self.markers = self._build_markers()
        self.robot_markers = self._build_robot_markers()
        self.marker_pub = self.create_publisher(MarkerArray, "apriltag/cell", 1)
        self.robot_pub = self.create_publisher(MarkerArray, "apriltag/robot", 1)
        self.fill_joints = _movable_joints(str(self.get_parameter("urdf_path").value))
        self.static = StaticTransformBroadcaster(self)
        self.static.sendTransform(self._static_transforms())
        if bool(self.get_parameter("joint_relay").value):
            self.joint_pub = self.create_publisher(JointState, "tile_view/joint_states", 10)
            self.create_subscription(JointState, str(self.get_parameter("joint_states_in").value), self._relay, 10)
        self.create_timer(2.0, self._publish)
        self._publish()
        self.get_logger().info(
            f"cell markers on /apriltag/cell ({len(self.markers.markers)}), chassis + camera views on "
            f"/apriltag/robot, camera frames {self.camera_frames['d435']} / {self.camera_frames['front_cam']}, "
            f"slots of {int(self.get_parameter('slot_layers').value)} layer(s) in '{self.pallet}'"
        )

    def _relay(self, msg):
        msg.header.stamp = self.get_clock().now().to_msg()
        missing = [name for name in self.fill_joints if name not in msg.name]
        if missing:
            msg.name = list(msg.name) + missing
            if len(msg.position) == len(msg.name) - len(missing):
                msg.position = list(msg.position) + [0.0] * len(missing)
            msg.velocity = []
            msg.effort = []
        self.joint_pub.publish(msg)

    def _publish(self):
        self.marker_pub.publish(self.markers)
        self.robot_pub.publish(self.robot_markers)

    def _static_transforms(self):
        base = str(self.get_parameter("base_frame").value)
        stamp = self.get_clock().now().to_msg()
        out = []
        names = ("d435", "front_cam") if bool(self.get_parameter("d435_static").value) else ("front_cam",)
        for name in names:
            pose = camera_in_base(self.map.cameras[name])
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = base
            tf.child_frame_id = self.camera_frames[name]
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
                float(v) for v in pose[:3, 3]
            )
            q = _quat(pose[:3, :3])
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
            out.append(tf)
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.world
        tf.child_frame_id = "pallet_map"
        tf.transform.rotation.w = 1.0
        out.append(tf)
        return out

    # -- markers ---------------------------------------------------------------

    def _marker(self, ns, mid, kind, frame=None):
        m = Marker()
        m.header.frame_id = frame or self.world
        m.ns = ns
        m.id = mid
        m.type = kind
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def _box(self, ns, mid, center, size, rgba, frame=None):
        m = self._marker(ns, mid, Marker.CUBE, frame)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in center)
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _text(self, ns, mid, position, text, height, rgba=(0.15, 0.3, 0.45, 1.0), frame=None):
        m = self._marker(ns, mid, Marker.TEXT_VIEW_FACING, frame)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in position)
        m.scale.z = height
        m.text = text
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _build_robot_markers(self):
        """Chassis footprint on base_link, and each camera's field of view in its optical frame."""
        array = MarkerArray()
        base = str(self.get_parameter("base_frame").value)
        hx, hy = self.map.half
        outline = self._marker("chassis", 0, Marker.LINE_STRIP, base)
        outline.scale.x = 0.015
        outline.color.r, outline.color.g, outline.color.b, outline.color.a = 0.1, 0.9, 1.0, 1.0
        z = 0.0
        for px, py in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy), (hx, hy)):
            outline.points.append(_point(px, py, z))
        array.markers.append(outline)
        arrow = self._marker("chassis", 1, Marker.ARROW, base)
        arrow.points = [_point(0.0, 0.0, z), _point(hx + 0.12, 0.0, z)]
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.03, 0.07, 0.08
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.1, 0.9, 1.0, 1.0
        array.markers.append(arrow)
        # Wheel contact circles, and the margin the planner keeps from paper.
        from wheel_robot_apriltag.tile_map import WHEEL_OFFSETS

        contact = float(self.get_parameter("wheel_contact").value)
        margin = float(self.get_parameter("sheet_margin").value)
        for w, (wx, wy) in enumerate(WHEEL_OFFSETS):
            for k, (radius, rgba) in enumerate(((contact, (0.15, 0.15, 0.15, 0.9)), (contact + margin, (1.0, 0.55, 0.1, 0.35)))):
                disc = self._marker("wheels", 2 * w + k, Marker.CYLINDER, base)
                disc.pose.position.x, disc.pose.position.y = wx, wy
                disc.pose.position.z = -float(self.get_parameter("base_height").value) + 0.004 + 0.002 * (1 - k)
                disc.scale.x = disc.scale.y = 2 * radius
                disc.scale.z = 0.002
                disc.color.r, disc.color.g, disc.color.b, disc.color.a = rgba
                array.markers.append(disc)
        depth = float(self.get_parameter("frustum_depth").value)
        for k, (name, color) in enumerate((("d435", (1.0, 0.85, 0.2)), ("front_cam", (1.0, 0.4, 0.8)))):
            camera = self.map.cameras[name]
            half_w = math.tan(math.radians(float(camera["hfov_deg"])) / 2.0)
            vfov = camera.get("vfov_deg")
            half_h = (math.tan(math.radians(float(vfov)) / 2.0) if vfov
                      else half_w * float(camera["height"]) / float(camera["width"]))
            frustum = self._marker("camera_view", k, Marker.LINE_LIST, self.camera_frames[name])
            frustum.scale.x = 0.008
            frustum.color.r, frustum.color.g, frustum.color.b, frustum.color.a = (*color, 0.9)
            corners = [_point(sx * half_w * depth, sy * half_h * depth, depth) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for i in range(4):
                frustum.points += [_point(0.0, 0.0, 0.0), corners[i], corners[i], corners[(i + 1) % 4]]
            array.markers.append(frustum)
            label = self._text("camera_view", 10 + k, (0.0, -0.05, 0.0), name, 0.06, (*color, 1.0),
                               frame=self.camera_frames[name])
            array.markers.append(label)
        return array

    def _build_markers(self):
        cell = self.map.cell
        array = MarkerArray()
        add = array.markers.append
        size = self.map.tile
        ox, oy = self.map.origin
        for row in range(self.map.count[1]):
            for col in range(self.map.count[0]):
                k = row * self.map.count[0] + col
                cx, cy = ox + (col + 0.5) * size, oy + (row + 0.5) * size
                add(self._box("tiles", k, (cx, cy, -0.002), (size - 0.006, size - 0.006, 0.002), (0.62, 0.82, 0.96, 1.0)))
                add(self._text("tile_names", k, (cx + size * 0.35, cy - size * 0.38, 0.01),
                               f"{COLUMNS[col]}{row + 1}", 0.09))
        px, py = cell["pallet_origin"]
        lx, ly = cell["pallet_footprint"]
        ph = float(cell.get("pallet_height", 0.1))
        riser = cell["riser"]
        add(self._box("pallet_map", 0, (px + lx / 2, py + ly / 2, ph / 2), (lx, ly, ph), (0.78, 0.65, 0.45, 0.35)))
        add(self._box("pallet_map", 1, (px + lx / 2, py + ly / 2, riser["top_z"] - riser["height"] / 2),
                      (lx, ly, riser["height"]), (0.62, 0.47, 0.30, 0.35)))
        # The paper under each floor tag (A4 in its tile corner): what the wheels avoid.
        sheet_w, sheet_h = cell["tiles"].get("sheet", (0.210, 0.297))
        k = 0
        for tag in self.map.tags.values():
            if "sheet_corner" not in tag:
                continue
            left, top = tag["sheet_corner"]
            outline = self._marker("sheets", k, Marker.LINE_STRIP)
            outline.scale.x = 0.006
            outline.color.r, outline.color.g, outline.color.b, outline.color.a = 1.0, 1.0, 1.0, 0.9
            for px, py in ((left, top), (left + sheet_w, top), (left + sheet_w, top - sheet_h), (left, top - sheet_h), (left, top)):
                outline.points.append(_point(px, py, 0.003))
            add(outline)
            k += 1
        sx, sy = cell["stand_xy"]
        ss = cell["stand_size"]
        add(self._box("stand", 0, (sx, sy, ss[2] / 2), ss, (0.6, 0.6, 0.6, 0.8)))
        add(self._text("stand", 1, (sx, sy, ss[2] + 0.12), "stand", 0.1, (0.9, 0.9, 0.9, 1.0)))
        for k, stop in enumerate(cell["stops"]):
            arrow = self._marker("stops", k, Marker.ARROW)
            arrow.pose.position.x, arrow.pose.position.y, arrow.pose.position.z = stop["x"], stop["y"], 0.02
            arrow.pose.orientation.z = math.sin(stop["yaw"] / 2)
            arrow.pose.orientation.w = math.cos(stop["yaw"] / 2)
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.3, 0.05, 0.05
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.95, 0.55, 0.1, 0.9
            add(arrow)
            add(self._text("stop_names", k, (stop["x"], stop["y"], 0.12), stop["name"], 0.07, (0.95, 0.55, 0.1, 1.0)))
        layers = max(0, int(self.get_parameter("slot_layers").value))
        slot_file = str(self.get_parameter("slot_file").value)
        slots = slots_from_file(slot_file, cell, layers) if slot_file else slots_in_pallet_frame(cell, layers)
        for k, (index, layer, center, box) in enumerate(slots):
            shade = 0.85 - 0.06 * (layer % 3)
            add(self._box("slots", k, center, (box[0] - 0.004, box[1] - 0.004, box[2] - 0.004),
                          (shade, 0.55, 0.2, 0.35), frame=self.pallet))
            add(self._text("slot_numbers", k, (center[0], center[1], center[2] + 0.07), str(index), 0.07,
                           (1.0, 1.0, 1.0, 1.0), frame=self.pallet))
        return array


def main():
    rclpy.init()
    node = TileCellViz()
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
