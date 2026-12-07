"""Forward kinematics along one URDF chain, with NumPy only.

Used to place the head D435: ``base_link -> waist_yaw_Link`` follows the torso
joints (lift, waist pitch, waist yaw); the camera is fixed on ``waist_yaw_Link``.

``config/torso_chain.urdf`` holds just those joints, so this works on the
robot without the full robot_description package.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

def _config_dir():
    """The package's config/: installed share first, else the source tree (symlink or develop installs)."""
    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("wheel_robot_apriltag")) / "config"
        if (share / "torso_chain.urdf").exists():
            return share
    except Exception:  # not in a ROS environment (plain pytest)
        pass
    return Path(__file__).resolve().parents[1] / "config"


CONFIG_DIR = _config_dir()
PACKAGE_DIR = CONFIG_DIR.parent
DEFAULT_URDF = CONFIG_DIR / "torso_chain.urdf"


def _rpy_matrix(roll, pitch, yaw):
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


def _axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


class Chain:
    """The joints from ``root`` to ``tip`` of a URDF."""

    def __init__(self, urdf_path=None, root="base_link", tip="waist_yaw_Link"):
        self.path = Path(urdf_path) if urdf_path else DEFAULT_URDF
        tree = ET.parse(self.path).getroot()
        by_child = {j.find("child").attrib["link"]: j for j in tree.findall("joint")}
        joints = []
        link = tip
        while link != root:
            joint = by_child.get(link)
            if joint is None:
                raise ValueError(f"{self.path}: no joint chain from {root} to {tip} (stuck at {link})")
            joints.append(joint)
            link = joint.find("parent").attrib["link"]
        self.root, self.tip = root, tip
        self.joints = []
        for joint in reversed(joints):
            origin = joint.find("origin")
            xyz = [float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis_el = joint.find("axis")
            axis = [float(v) for v in axis_el.attrib["xyz"].split()] if axis_el is not None else [1.0, 0.0, 0.0]
            fixed = np.eye(4)
            fixed[:3, :3] = _rpy_matrix(*rpy)
            fixed[:3, 3] = xyz
            self.joints.append((joint.attrib["name"], joint.attrib.get("type", "fixed"), fixed, np.asarray(axis)))
        self.names = [name for name, kind, _, _ in self.joints if kind != "fixed"]

    def transform(self, positions):
        """4x4 ``root -> tip`` for joint ``positions`` (dict name -> value; missing = 0)."""
        T = np.eye(4)
        for name, kind, fixed, axis in self.joints:
            T = T @ fixed
            value = float(positions.get(name, 0.0))
            if kind in ("revolute", "continuous"):
                motion = np.eye(4)
                motion[:3, :3] = _axis_angle(axis, value)
                T = T @ motion
            elif kind == "prismatic":
                motion = np.eye(4)
                motion[:3, 3] = np.asarray(axis, float) / np.linalg.norm(axis) * value
                T = T @ motion
        return T


def extract_chain(full_urdf, out_path, root="base_link", tip="waist_yaw_Link"):
    """Write a URDF holding only the links and joints from ``root`` to ``tip``."""
    tree = ET.parse(full_urdf).getroot()
    by_child = {j.find("child").attrib["link"]: j for j in tree.findall("joint")}
    keep_joints, keep_links = [], {root}
    link = tip
    while link != root:
        joint = by_child[link]
        keep_joints.append(joint)
        keep_links.add(link)
        link = joint.find("parent").attrib["link"]
    out = ET.Element("robot", {"name": tree.attrib.get("name", "robot") + "_torso_chain"})
    out.append(ET.Comment(f" {root} -> {tip}, extracted from {Path(full_urdf).name} by urdf_chain.extract_chain "))
    for name in [root] + [j.find("child").attrib["link"] for j in reversed(keep_joints)]:
        ET.SubElement(out, "link", {"name": name})
    for joint in reversed(keep_joints):
        copy = ET.SubElement(out, "joint", {"name": joint.attrib["name"], "type": joint.attrib.get("type", "fixed")})
        for tag in ("origin", "parent", "child", "axis", "limit"):
            element = joint.find(tag)
            if element is not None:
                ET.SubElement(copy, tag, dict(element.attrib))
    ET.indent(out)
    Path(out_path).write_text(ET.tostring(out, encoding="unicode") + "\n")
