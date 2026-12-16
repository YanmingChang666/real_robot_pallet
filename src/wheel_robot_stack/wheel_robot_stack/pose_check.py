"""Put the robot straight at a stop with given joints and check the poses (no Isaac, no driving).

Input: a state file from retarget_stack (``retarget_out/<stop>_<time>.yaml``; the
newest one by default), or ``--stop`` with ``--measured`` to compute the poses here.
For every state the chassis stands at the state's ``base`` (the measured real
pose) and the torso / left arm take the state's joints. Checked:

* joint limits: the URDF lift range and the vendor arm limits (J6/J7 rule);
* clearance of every robot link (its URDF collision mesh) to the cell: the
  stand, the pallet, the riser, the cartons already placed on layer 1 (the
  slots before this park's slot) and, at the pickup, the carton on the stand;
* the carried carton (from the state after the vacuum turns on until the one
  that turns it off), against the cell and against the robot's own links;
* the same along the joint-interpolated move from the state before (what a
  joint move of the controller does), at ``--path-steps`` points.

The gripper may touch the carton it picks at pick_contact; the carried carton
may touch the gripper. Everything else closer than ``--warn-mm`` (10) is a
warning, overlapping is a collision.

    tools/pose_check.sh                                   # newest retarget_out file, report
    tools/pose_check.sh retarget_out/park_far_2_*.yaml --view
    tools/pose_check.sh --stop park_east_4 --measured=1.0961,0.3652,179.4 --view

``--view`` starts robot_state_publisher and RViz: the robot at the stop, the cell,
the placed cartons (brown), the target slot (green), the carried carton (orange)
and the closest points of a warning (yellow) or collision (red). In the terminal:
Enter = next state, p = previous, <n> or a name = jump, m = animate the move into
the current state, q = quit.
"""

import argparse
import glob
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from wheel_robot_stack.arm_remap import GROUP, default_map, default_urdf, stop_lookup
from wheel_robot_stack.chain import _axis_angle, _rpy, _transform, chassis_transform

BASE_Z = 0.04
CARTON = (0.40, 0.30, 0.10)  # long side across the cup's y axis (as picked: 400 mm along x, cup yaw 90)
GRIPPER = {"torque_sensor_L", "torque_sensor_L_tool", "vacuum_gripper_L", "suction_tcp_L", "tool0_L", "Link7_L"}
# right arm and wheels are not in the states: right arm tucked as on the real robot (bags/nav_20261214_032528)
OTHER_JOINTS = {
    "Link1_R_joint": 1.9495, "Link2_R_joint": -1.0399, "Link3_R_joint": -2.8244, "Link4_R_joint": -2.3478,
    "Link5_R_joint": -0.4454, "Link6_R_joint": -0.5975, "Link7_R_joint": 0.2997,
}


# ---------------------------------------------------------------- robot model

def _load_stl(path):
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        points = [[float(v) for v in line.split()[1:4]] for line in data.decode(errors="ignore").splitlines()
                  if line.strip().startswith("vertex")]
        return np.array(points, float)
    count = struct.unpack("<I", data[80:84])[0]
    raw = np.frombuffer(data[84:84 + count * 50], dtype=np.uint8).reshape(count, 50)
    tri = raw[:, 12:48].copy().view("<f4").reshape(count * 3, 3)
    return tri.astype(float)


def _package_path(uri, urdf_dir):
    if uri.startswith("package://"):
        package, rest = uri[len("package://"):].split("/", 1)
        candidates = []
        try:
            from ament_index_python.packages import get_package_share_directory

            candidates.append(Path(get_package_share_directory(package)) / rest)
        except Exception:
            pass
        here = Path(__file__).resolve()
        for up in here.parents:
            candidates.append(up / "src" / package / rest)
            candidates.append(up / package / rest)
        for c in candidates:
            if c.exists():
                return c
        raise FileNotFoundError(uri)
    path = Path(uri.replace("file://", ""))
    return path if path.is_absolute() else Path(urdf_dir) / path


def _box_points(size, step=0.02):
    """Points on the surface of a box centred at the origin."""
    axes = [np.linspace(-s / 2.0, s / 2.0, max(2, int(math.ceil(s / step)) + 1)) for s in size]
    points = []
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        u, v = np.meshgrid(axes[i], axes[j])
        for sign in (-1.0, 1.0):
            p = np.zeros((u.size, 3))
            p[:, i], p[:, j], p[:, k] = u.ravel(), v.ravel(), sign * size[k] / 2.0
            points.append(p)
    return np.vstack(points)


class Robot:
    """Every link's world pose (tree FK from the URDF) and its collision points."""

    def __init__(self, urdf_path=None, max_points=1500):
        self.urdf_path = urdf_path or default_urdf()
        self.xml = Path(self.urdf_path).read_text()
        root = ET.fromstring(self.xml)
        self.joints = []
        self.limits = {}
        for joint in root.iter("joint"):
            if joint.get("type") is None:
                continue
            origin = joint.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis_el = joint.find("axis")
            axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
            limit = joint.find("limit")
            if limit is not None and joint.get("type") in ("revolute", "prismatic"):
                self.limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
            self.joints.append({"name": joint.get("name"), "type": joint.get("type"),
                                "parent": joint.find("parent").get("link"), "child": joint.find("child").get("link"),
                                "origin": _transform(_rpy(*rpy), xyz), "axis": axis / (np.linalg.norm(axis) or 1.0)})
        self.movable = [j["name"] for j in self.joints if j["type"] in ("revolute", "continuous", "prismatic")]
        # parents before children
        order, known = [], {"base_link"}
        pending = list(self.joints)
        while pending:
            rest = []
            for j in pending:
                (order if j["parent"] in known else rest).append(j)
                if j["parent"] in known:
                    known.add(j["child"])
            if len(rest) == len(pending):
                break
            pending = rest
        self.order = order
        rng = np.random.default_rng(0)
        self.points = {}
        urdf_dir = Path(self.urdf_path).parent
        for link in root.iter("link"):
            clouds = []
            for col in link.findall("collision"):
                origin = col.find("origin")
                xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
                rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
                T = _transform(_rpy(*rpy), xyz)
                geom = col.find("geometry")[0]
                if geom.tag == "mesh":
                    pts = np.unique(_load_stl(_package_path(geom.get("filename"), urdf_dir)), axis=0)
                    if geom.get("scale"):
                        pts = pts * np.array([float(v) for v in geom.get("scale").split()])
                elif geom.tag == "box":
                    pts = _box_points([float(v) for v in geom.get("size").split()])
                elif geom.tag == "cylinder":
                    r, h = float(geom.get("radius")), float(geom.get("length"))
                    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
                    ring = np.c_[r * np.cos(a), r * np.sin(a)]
                    pts = np.vstack([np.c_[ring, np.full(24, z)] for z in np.linspace(-h / 2, h / 2, 5)])
                else:
                    continue
                clouds.append((T[:3, :3] @ pts.T).T + T[:3, 3])
            if clouds:
                cloud = np.vstack(clouds)
                if len(cloud) > max_points:
                    cloud = cloud[rng.choice(len(cloud), max_points, replace=False)]
                self.points[link.get("name")] = cloud

    def link_poses(self, values, base_pose):
        poses = {"base_link": chassis_transform(*base_pose, z=BASE_Z)}
        for j in self.order:
            T = poses[j["parent"]] @ j["origin"]
            q = float(values.get(j["name"], 0.0))
            if j["type"] in ("revolute", "continuous"):
                T = T @ _transform(_axis_angle(j["axis"], q), (0.0, 0.0, 0.0))
            elif j["type"] == "prismatic":
                T = T @ _transform(np.eye(3), j["axis"] * q)
            poses[j["child"]] = T
        return poses


# ---------------------------------------------------------------- the cell

class Box:
    def __init__(self, name, centre, size, yaw=0.0, kind="cell"):
        self.name, self.kind = name, kind
        self.T = _transform(_axis_angle((0, 0, 1), yaw), centre)
        self.size = np.asarray(size, float)

    def signed_distance(self, points):
        """Distance of each world point to the box surface; negative inside."""
        inv = np.linalg.inv(self.T)
        local = (inv[:3, :3] @ points.T).T + inv[:3, 3]
        q = np.abs(local) - self.size / 2.0
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    def surface(self, step=0.02):
        pts = _box_points(self.size, step)
        return (self.T[:3, :3] @ pts.T).T + self.T[:3, 3]


def cell_boxes(map_path, stop, layout=None):
    """Stand, pallet, riser, the layer-1 cartons already placed before this park's slot, and the target.

    ``layout`` ({"cartons": [...], "target": {...}}, each {name, centre (x, y), size (x, y, z)}, from a
    state file such as plan_ring8's) replaces the eleven-carton pattern.
    """
    import json

    from wheel_robot_stack import eleven
    from wheel_robot_stack.pattern import PALLET_FOOTPRINT, PALLET_ORIGIN

    cell = json.loads(Path(map_path).read_text())["cell"]
    boxes = []
    sx, sy = cell["stand_xy"]
    w, d, h = cell["stand_size"]
    boxes.append(Box("stand", (sx, sy, h / 2.0), (w, d, h)))
    (ox, oy), (fx, fy) = cell["pallet_origin"], cell["pallet_footprint"]
    ph = float(cell.get("pallet_height", 0.10))
    boxes.append(Box("pallet", (ox + fx / 2.0, oy + fy / 2.0, ph / 2.0), (fx, fy, ph)))
    riser = cell.get("riser", {})
    top = float(riser.get("top_z", ph))
    if riser:
        rh = float(riser.get("height", top - ph))
        boxes.append(Box("riser", (ox + fx / 2.0, oy + fy / 2.0, top - rh / 2.0), (fx, fy, rh)))
    sim_c = (PALLET_ORIGIN[0] + PALLET_FOOTPRINT[0] / 2.0, PALLET_ORIGIN[1] + PALLET_FOOTPRINT[1] / 2.0)
    shift = (ox + fx / 2.0 - sim_c[0], oy + fy / 2.0 - sim_c[1])
    target = None
    if layout and stop != "pickup":
        # "bottom": height of the carton's underside above the riser top (0 = first layer)
        for entry in layout.get("cartons") or []:
            (cx, cy), size = entry["centre"], entry["size"]
            z = top + float(entry.get("bottom", 0.0)) + size[2] / 2.0
            boxes.append(Box(f"carton {entry['name']}", (cx, cy, z), size, kind="carton"))
        entry = layout.get("target")
        if entry:
            (cx, cy), size = entry["centre"], entry["size"]
            z = top + float(entry.get("bottom", 0.0)) + size[2] / 2.0
            target = Box(entry["name"], (cx, cy, z), size, kind="target")
        return boxes, target
    slots = [s for s in eleven.layer_slots(0) if s.role != "center"]
    for slot in slots if stop != "pickup" else []:
        size = eleven.box_size(slot)
        centre = (slot.x + shift[0], slot.y + shift[1], top + CARTON[2] / 2.0)
        if stop.endswith(f"_{slot.index + 1}"):
            target = Box(f"slot {slot.index + 1}", centre, (size[0], size[1], CARTON[2]), kind="target")
            break
        boxes.append(Box(f"carton {slot.index + 1}", centre, (size[0], size[1], CARTON[2]), kind="carton"))
    if stop == "pickup":
        # the carton waiting on the stand: 400 mm along x, top at the stand top + 0.10
        target = Box("stand carton", (sx, sy, h + CARTON[2] / 2.0), (CARTON[0], CARTON[1], CARTON[2]), kind="pick")
        boxes.append(target)
    elif target is None:
        boxes = boxes  # a stop without a layer-1 slot: only the fixed cell
    return boxes, target


def carried_box(cup_T):
    """The carton under the cup: 0.30 along the cup's x, 0.40 along its y, 0.10 along its z (cup z points down)."""
    box = Box("carried carton", (0, 0, 0), (CARTON[1], CARTON[0], CARTON[2]), kind="carried")
    box.T = cup_T @ _transform(np.eye(3), (0.0, 0.0, CARTON[2] / 2.0))
    return box


# ---------------------------------------------------------------- checks

def check_state(robot, boxes, q, base, carrying, allow_pick_contact, warn_m, lifting_off=False):
    """[(clearance m, what a, what b, point)], sorted; plus the carried box (or None)."""
    poses = robot.link_poses(q, base)
    found = []
    carried = carried_box(poses["suction_tcp_L"]) if carrying else None
    for link, cloud in robot.points.items():
        if link not in poses:
            continue
        T = poses[link]
        world = (T[:3, :3] @ cloud.T).T + T[:3, 3]
        for box in boxes:
            if box.kind == "pick" and (carrying or (link in GRIPPER and allow_pick_contact)):
                continue  # lifted: it is the carried carton now; at contact the cup touches it
            if box.name in ("pallet", "riser") and link.startswith(("base_link", "wheel_")):
                continue
            d = box.signed_distance(world)
            i = int(np.argmin(d))
            found.append((float(d[i]), link, box.name, world[i]))
        if carried is not None and link not in GRIPPER and not link.startswith("wheel_"):
            d = carried.signed_distance(world)
            i = int(np.argmin(d))
            found.append((float(d[i]), link, "carried carton", world[i]))
    if carried is not None:
        surface = carried.surface()
        for box in boxes:
            if box.kind == "pick" or (lifting_off and box.name == "stand"):
                continue  # the carton being lifted off its own place
            d = box.signed_distance(surface)
            i = int(np.argmin(d))
            found.append((float(d[i]), "carried carton", box.name, surface[i]))
    found.sort(key=lambda r: r[0])
    return found, carried, poses


def limit_problems(robot, q):
    from wheel_robot_nav.arm_limits import arm_errors

    out = []
    for name in ("linear_Link", "waist_pitch_Link", "waist_yaw_Link"):
        lo, hi = robot.limits.get(name, (-math.inf, math.inf))
        if not lo - 1e-6 <= q[name] <= hi + 1e-6:
            out.append(f"{name} {q[name]:.4f} outside [{lo:.3f}, {hi:.3f}]")
    out += arm_errors({n: q[n] for n in GROUP if n.startswith("Link")})
    return out


def load_states(path):
    data = yaml.safe_load(Path(path).read_text()) or {}
    names = data["joint_names"]
    states = []
    for entry in data["states"]:
        q = dict(zip(names, (float(v) for v in entry["joints"])))
        x, y, yaw = (float(v) for v in str(entry["base"]).split(","))
        states.append({"name": entry["name"], "description": entry.get("description", ""),
                       "q": q, "base": (x, y, math.radians(yaw)), "suction": entry.get("suction")})
    stop = data.get("stop") or Path(path).stem.rsplit("_", 2)[0]
    layout = {"cartons": data.get("cartons"), "target": data.get("target")} if "target" in data else None
    return stop, states, layout


def states_from_retarget(stop, measured):
    from wheel_robot_stack.retarget_stack import load_layer, retarget, sim_states, _default_layer

    stops = stop_lookup(default_map())
    layer_path = _default_layer()
    rows, _note = retarget(stop, stops[stop], measured, load_layer(layer_path) if layer_path else None)
    data = sim_states(stop, measured, rows, "pose_check")
    out = []
    for entry in data["states"]:
        out.append({"name": entry["name"], "description": entry["description"],
                    "q": dict(zip(data["joint_names"], entry["joints"])), "base": measured, "suction": entry.get("suction")})
    return out


def carrying_flags(stop, states):
    """Whether the carton hangs on the cup at each state (pickup: after contact; park: until place)."""
    holding = stop != "pickup"
    flags = []
    for s in states:
        flags.append(holding)
        if str(s.get("suction")).lower() in ("on", "true"):
            holding = True
        elif str(s.get("suction")).lower() in ("off", "false"):
            holding = False
    return flags


def full_q(robot, q):
    values = {n: 0.0 for n in robot.movable}
    values.update(OTHER_JOINTS)
    values.update(q)
    return values


def report(robot, boxes, stop, states, warn_m, path_steps, target=None):
    flags = carrying_flags(stop, states)
    results = []
    print(f"站点 {stop}: {len(states)} 个状态，底盘 ({states[0]['base'][0]:.4f}, {states[0]['base'][1]:.4f}, "
          f"{math.degrees(states[0]['base'][2]):.2f}°)；障碍: " + ", ".join(b.name for b in boxes))
    placed = list(boxes)  # grows by the target once the vacuum lets go of it
    for k, s in enumerate(states):
        boxes = placed
        q = full_q(robot, s["q"])
        problems = limit_problems(robot, q)
        allow = s["name"] == "pick_contact"
        found, carried, poses = check_state(robot, boxes, q, s["base"], flags[k], allow, warn_m)
        worst = found[0] if found else (math.inf, "", "", None)
        path_worst = (math.inf, "", "", None)
        if k > 0 and path_steps > 0:
            q0 = full_q(robot, states[k - 1]["q"])
            for f in np.linspace(0.0, 1.0, path_steps + 2)[1:-1]:
                qi = {n: q0[n] + f * (q[n] - q0[n]) for n in q}
                # held during the move into k iff held after state k-1's vacuum switch, i.e. flags[k]
                fi, _c, _p = check_state(robot, boxes, qi, s["base"], flags[k],
                                         allow or states[k - 1]["name"] == "pick_contact", warn_m,
                                         lifting_off=states[k - 1]["name"] == "pick_contact")
                if fi and fi[0][0] < path_worst[0]:
                    path_worst = fi[0]
        cup = poses["suction_tcp_L"]
        level = "OK"
        if problems or worst[0] < 0 or path_worst[0] < 0:
            level = "FAIL"
        elif worst[0] < warn_m or path_worst[0] < warn_m:
            level = "WARN"
        line = (f"  {k:2d} {s['name']:<16} {level:<4} cup ({cup[0, 3]:+.3f}, {cup[1, 3]:+.3f}, {cup[2, 3]:+.3f})"
                f"{' 携箱' if flags[k] else '     '}  最近 {worst[0] * 1000:6.1f} mm {worst[1]}↔{worst[2]}")
        if k > 0 and path_steps > 0:
            line += f" | 运动中 {path_worst[0] * 1000:6.1f} mm {path_worst[1]}↔{path_worst[2]}"
        print(line)
        for p in problems:
            print(f"       关节超限: {p}")
        results.append({"state": s, "level": level, "found": found, "carried": carried, "path_worst": path_worst,
                        "carrying": flags[k], "boxes": list(boxes)})
        if str(s.get("suction")).lower() in ("off", "false") and target is not None and stop != "pickup":
            placed = boxes + [Box(f"placed {target.name}", target.T[:3, 3], target.size, kind="carton")]
            placed[-1].T = target.T
    bad = [r for r in results if r["level"] == "FAIL"]
    warn = [r for r in results if r["level"] == "WARN"]
    print(f"结果: {len(results) - len(bad) - len(warn)} OK, {len(warn)} WARN (< {warn_m * 1000:.0f} mm), {len(bad)} FAIL")
    return results


# ---------------------------------------------------------------- RViz view

def view(robot, boxes, target, stop, states, results, warn_m):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from tf2_ros import StaticTransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    params = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump({"/**": {"ros__parameters": {"robot_description": robot.xml}}}, params)
    params.close()
    procs = [subprocess.Popen(["ros2", "run", "robot_state_publisher", "robot_state_publisher",
                               "--ros-args", "--params-file", params.name,
                               "-r", "joint_states:=/pose_check/joint_states"], start_new_session=True)]
    rviz = Path(__file__).resolve().parent.parent / "config" / "pose_check.rviz"
    if not rviz.exists():
        try:
            from ament_index_python.packages import get_package_share_directory

            rviz = Path(get_package_share_directory("wheel_robot_stack")) / "config" / "pose_check.rviz"
        except Exception:
            pass
    procs.append(subprocess.Popen(["rviz2", "-d", str(rviz)], start_new_session=True))
    rclpy.init()
    node = rclpy.create_node("pose_check")
    joints_pub = node.create_publisher(JointState, "/pose_check/joint_states", 10)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    markers_pub = node.create_publisher(MarkerArray, "/pose_check/markers", latched)
    static = StaticTransformBroadcaster(node)
    current = {"k": 0, "q": full_q(robot, states[0]["q"])}

    def box_marker(i, box, rgba, ns):
        m = Marker()
        m.header.frame_id = "world"
        m.ns, m.id, m.type, m.action = ns, i, Marker.CUBE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in box.T[:3, 3])
        from wheel_robot_stack.arm_base import quat_xyzw

        q = quat_xyzw(box.T[:3, :3])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in box.size)
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def text_marker(i, xyz, text, rgba, size=0.06):
        m = Marker()
        m.header.frame_id = "world"
        m.ns, m.id, m.type, m.action = "text", i, Marker.TEXT_VIEW_FACING, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
        m.scale.z = size
        m.text = text
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def publish_markers(k, carried=None, worst=None):
        array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        array.markers.append(clear)
        colours = {"cell": (0.6, 0.6, 0.65, 0.5), "carton": (0.55, 0.38, 0.2, 0.85), "pick": (0.55, 0.38, 0.2, 0.85),
                   "target": (0.1, 0.8, 0.2, 0.35)}
        shown = results[k]["boxes"]
        for i, box in enumerate(shown + ([target] if target is not None and target not in shown
                                          and not any(b.name == f"placed {target.name}" for b in shown) else [])):
            array.markers.append(box_marker(i, box, colours.get(box.kind, (0.6, 0.6, 0.6, 0.5)), "cell"))
        if carried is not None:
            array.markers.append(box_marker(100, carried, (1.0, 0.55, 0.0, 0.85), "carried"))
        r = results[k]
        colour = {"OK": (0.2, 1.0, 0.2, 1.0), "WARN": (1.0, 0.85, 0.0, 1.0), "FAIL": (1.0, 0.1, 0.1, 1.0)}[r["level"]]
        base = states[k]["base"]
        array.markers.append(text_marker(200, (base[0], base[1], 1.75),
                                         f"{k}: {states[k]['name']}  {r['level']}", colour, 0.08))
        if worst is not None and worst[3] is not None and worst[0] < warn_m:
            m = Marker()
            m.header.frame_id = "world"
            m.ns, m.id, m.type, m.action = "closest", 300, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in worst[3])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.04
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.1, 0.1, 1.0) if worst[0] < 0 else (1.0, 0.85, 0.0, 1.0)
            array.markers.append(m)
            array.markers.append(text_marker(301, worst[3] + np.array([0, 0, 0.06]),
                                             f"{worst[1]}↔{worst[2]} {worst[0] * 1000:.0f} mm",
                                             (m.color.r, m.color.g, m.color.b, 1.0), 0.04))
        markers_pub.publish(array)

    def send_base(base):
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "world", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = base[0], base[1], BASE_Z
        t.transform.rotation.z, t.transform.rotation.w = math.sin(base[2] / 2.0), math.cos(base[2] / 2.0)
        static.sendTransform(t)

    def publish_joints():
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = list(current["q"])
        msg.position = [float(current["q"][n]) for n in msg.name]
        joints_pub.publish(msg)

    def show(k):
        k = max(0, min(len(states) - 1, k))
        current["k"] = k
        current["q"] = full_q(robot, states[k]["q"])
        send_base(states[k]["base"])
        r = results[k]
        publish_markers(k, r["carried"], r["found"][0] if r["found"] else None)
        print(f"-> {k}: {states[k]['name']}  {r['level']}  {states[k]['description']}", flush=True)

    def animate(k):
        if k == 0:
            return
        q0, q1 = full_q(robot, states[k - 1]["q"]), full_q(robot, states[k]["q"])
        for f in np.linspace(0.0, 1.0, 40):
            current["q"] = {n: q0[n] + f * (q1[n] - q0[n]) for n in q1}
            time.sleep(0.05)
        show(k)

    node.create_timer(0.05, publish_joints)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    time.sleep(1.0)
    show(0)
    print("Enter=下一个  p=上一个  <n>|<名字>=跳转  m=动画演示进入当前状态  q=退出", flush=True)
    names = {s["name"]: i for i, s in enumerate(states)}
    try:
        while True:
            text = input().strip()
            if text == "q":
                break
            if text == "":
                show(current["k"] + 1)
            elif text == "p":
                show(current["k"] - 1)
            elif text == "m":
                animate(current["k"])
            elif text.isdigit():
                show(int(text))
            elif text in names:
                show(names[text])
            else:
                print("?", flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        import signal

        for p in procs:  # ros2 run leaves its child running: stop the whole group
            try:
                os.killpg(p.pid, signal.SIGINT)
                p.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        rclpy.try_shutdown()
        os.unlink(params.name)


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("states", nargs="?", default="", help="retarget_stack state file (default: newest in retarget_out/)")
    parser.add_argument("--stop", default="")
    parser.add_argument("--measured", default="", help="x,y,yaw_deg: compute the poses here instead of a file")
    parser.add_argument("--map", default=None)
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--warn-mm", type=float, default=10.0)
    parser.add_argument("--path-steps", type=int, default=8, help="points checked along each joint move (0 = off)")
    parser.add_argument("--view", action="store_true", help="RViz: robot at the stop, step through the states")
    args = parser.parse_args(argv)
    if args.measured:
        if not args.stop:
            parser.error("--measured needs --stop")
        x, y, yaw = (float(v) for v in args.measured.split(","))
        stop, states, layout = args.stop, states_from_retarget(args.stop, (x, y, math.radians(yaw))), None
    else:
        path = args.states
        if not path:
            files = sorted(glob.glob("retarget_out/*.yaml"), key=os.path.getmtime)
            if not files:
                parser.error("no state file: give one, or --stop and --measured")
            path = files[-1]
        print(f"状态文件 {path}")
        stop, states, layout = load_states(path)
    robot = Robot(args.urdf)
    boxes, target = cell_boxes(args.map or default_map(), stop, layout)
    results = report(robot, boxes, stop, states, args.warn_mm / 1000.0, args.path_steps, target)
    if args.view:
        view(robot, boxes, target, stop, states, results, args.warn_mm / 1000.0)
    return 0 if all(r["level"] != "FAIL" for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
