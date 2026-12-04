"""RViz view of the 1 x 1 tile cell: floor, pallet, slots, stops, cameras.

Publishes
* ``/apriltag/cell`` (``MarkerArray``, every 2 s): the 6 x 6 light-blue tiles
  with their names, the stand, the map's pallet and riser (``world``), the
  stacker stops as arrows, and the carton slots of the first ``slot_layers``
  layers with their numbers. Slots are in the ``pallet`` frame, so they sit on
  the measured pallet once ``apriltag_tile_localize`` has seen a pallet tag.
* Static TF ``base_link`` -> ``d435_optical`` and ``front_cam_optical``
  (the cameras' optical frames from the tag map; the URDF has no camera
  links), and ``world`` -> ``pallet_map`` (where the map puts the pallet).
* With ``joint_relay``: ``/isaac_joint_states`` re-stamped with this node's
  clock on ``/tile_view/joint_states``, for a ``robot_state_publisher``
  whose transforms must share a time base with the localizer's.
"""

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


class TileCellViz(Node):
    def __init__(self):
        super().__init__("apriltag_tile_cell_viz")
        self.declare_parameter("map_path", "")
        self.declare_parameter("slot_layers", 1)
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("pallet_frame", "pallet")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("joint_relay", True)
        path = str(self.get_parameter("map_path").value) or None
        self.map = TileMap(path)
        self.world = str(self.get_parameter("world_frame").value)
        self.pallet = str(self.get_parameter("pallet_frame").value)
        self.markers = self._build_markers()
        self.marker_pub = self.create_publisher(MarkerArray, "apriltag/cell", 1)
        self.static = StaticTransformBroadcaster(self)
        self.static.sendTransform(self._static_transforms())
        if bool(self.get_parameter("joint_relay").value):
            self.joint_pub = self.create_publisher(JointState, "tile_view/joint_states", 10)
            self.create_subscription(JointState, "isaac_joint_states", self._relay, 10)
        self.create_timer(2.0, self._publish)
        self._publish()
        self.get_logger().info(
            f"cell markers on /apriltag/cell ({len(self.markers.markers)}), camera frames d435_optical / "
            f"front_cam_optical, slots of {int(self.get_parameter('slot_layers').value)} layer(s) in '{self.pallet}'"
        )

    def _relay(self, msg):
        msg.header.stamp = self.get_clock().now().to_msg()
        self.joint_pub.publish(msg)

    def _publish(self):
        self.marker_pub.publish(self.markers)

    def _static_transforms(self):
        base = str(self.get_parameter("base_frame").value)
        stamp = self.get_clock().now().to_msg()
        out = []
        for name in ("d435", "front_cam"):
            pose = camera_in_base(self.map.cameras[name])
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = base
            tf.child_frame_id = f"{name}_optical"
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
        for k, (index, layer, center, box) in enumerate(slots_in_pallet_frame(cell, layers)):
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
