"""Forward kinematics and local (damped least squares) IK for base_link -> suction_tcp_L.

Built from the URDF move_group uses (the robot_description topic). The IK is
local on purpose: from a seed it moves the seven arm joints a little to put
the cup on the target, with the torso given, and pulls the spare degree of
freedom toward a preferred posture. Walking it along a path in small steps
keeps the arm on one branch, which the KDL plugin (random restarts) does not.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle(axis, angle):
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def _transform(rotation, translation):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def chassis_transform(x, y, yaw, z=0.04):
    return _transform(_axis_angle((0.0, 0.0, 1.0), yaw), (x, y, z))


def rotation_error(target, current):
    """Rotation vector taking ``current`` to ``target`` (both 3x3), in world."""
    r = target @ current.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return v * (angle / (2.0 * math.sin(angle))) if angle < math.pi - 1e-6 else v * 0.5 * math.pi


class Chain:
    def __init__(self, urdf_xml, base="base_link", tip="suction_tcp_L"):
        root = ET.fromstring(urdf_xml)
        by_child = {}
        for joint in root.iter("joint"):
            if joint.get("type") is None:  # transmission <joint> entries
                continue
            origin = joint.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis_el = joint.find("axis")
            axis = [float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()]
            norm = math.sqrt(sum(a * a for a in axis)) or 1.0
            limit = joint.find("limit")
            by_child[joint.find("child").get("link")] = {
                "name": joint.get("name"),
                "type": joint.get("type"),
                "parent": joint.find("parent").get("link"),
                "origin": _transform(_rpy(*rpy), xyz),
                "axis": [a / norm for a in axis],
                "limit": (float(limit.get("lower", "-inf")), float(limit.get("upper", "inf"))) if limit is not None else None,
            }
        joints = []
        link = tip
        while link != base:
            if link not in by_child:
                raise ValueError(f"{tip} is not below {base} in the URDF")
            joints.append(by_child[link])
            link = by_child[link]["parent"]
        self.joints = list(reversed(joints))
        self.names = [j["name"] for j in self.joints if j["type"] in ("revolute", "continuous", "prismatic")]

    def fk(self, values, chassis):
        """4x4 world pose of the tip; ``chassis`` is a 4x4 world pose of base_link."""
        out = np.array(chassis, dtype=float)
        for joint in self.joints:
            out = out @ joint["origin"]
            kind = joint["type"]
            if kind in ("revolute", "continuous"):
                out = out @ _transform(_axis_angle(joint["axis"], values[joint["name"]]), (0.0, 0.0, 0.0))
            elif kind == "prismatic":
                out = out @ _transform(np.eye(3), np.array(joint["axis"]) * values[joint["name"]])
        return out

    def jacobian(self, values, chassis, names):
        """Geometric Jacobian (6 x len(names): linear over angular, world frame) and the tip pose."""
        out = np.array(chassis, dtype=float)
        axes = {}
        for joint in self.joints:
            out = out @ joint["origin"]
            kind = joint["type"]
            name = joint["name"]
            if kind in ("revolute", "continuous", "prismatic"):
                axes[name] = (kind, out[:3, :3] @ np.array(joint["axis"]), out[:3, 3].copy())
            if kind in ("revolute", "continuous"):
                out = out @ _transform(_axis_angle(joint["axis"], values[name]), (0.0, 0.0, 0.0))
            elif kind == "prismatic":
                out = out @ _transform(np.eye(3), np.array(joint["axis"]) * values[name])
        tip = out[:3, 3]
        columns = []
        for name in names:
            kind, axis, origin = axes[name]
            if kind == "prismatic":
                columns.append(np.concatenate([axis, np.zeros(3)]))
            else:
                columns.append(np.concatenate([np.cross(axis, tip - origin), axis]))
        return np.array(columns).T, out

    def solve(self, target, values, chassis, names, prefer=None, limits=None, iterations=60, damping=0.02,
              tolerance=(2e-4, 2e-3), pull=0.05):
        """Local IK: move ``names`` from ``values`` until the tip is at ``target`` (4x4).

        Returns the new values dict, or None if it does not converge.
        """
        q = dict(values)
        for _ in range(iterations):
            jac, pose = self.jacobian(q, chassis, names)
            error = np.concatenate([target[:3, 3] - pose[:3, 3], rotation_error(target[:3, :3], pose[:3, :3])])
            if np.linalg.norm(error[:3]) < tolerance[0] and np.linalg.norm(error[3:]) < tolerance[1]:
                return q
            jjt = jac @ jac.T + (damping ** 2) * np.eye(6)
            pinv = jac.T @ np.linalg.solve(jjt, np.eye(6))
            dq = pinv @ error
            if prefer is not None:
                # exact projector: the damped one leaks the posture pull into the cup pose
                null = np.eye(len(names)) - np.linalg.pinv(jac, rcond=1e-3) @ jac
                dq = dq + null @ (pull * np.array([prefer.get(n, q[n]) - q[n] for n in names]))
            biggest = float(np.max(np.abs(dq)))
            if biggest > 0.2:
                dq *= 0.2 / biggest
            for name, delta in zip(names, dq):
                q[name] += float(delta)
                if limits and name in limits:
                    lower, upper = limits[name]
                    q[name] = min(upper, max(lower, q[name]))
        return None
