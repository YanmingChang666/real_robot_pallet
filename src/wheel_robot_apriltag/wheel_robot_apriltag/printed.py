"""Printed floor and pallet AprilTags, and the chassis pose at each one.

The sheets in ``docs/apriltag_print`` are the tags in
``wheel_robot_floor_tags.json``. A floor tag's goal is the chassis pose that
puts ``floor_cam`` on that tag: drive there in a straight line, then yaw.
Pallet tags stay on the pallet face and are used to measure the pallet, not
as a place to park.
"""

import json
import math
from pathlib import Path

import numpy as np

from wheel_robot_apriltag.floor_scene import floor_ahead_distance, _stops
from wheel_robot_apriltag.waypoints import Stop
from wheel_robot_stack.pattern import PALLET_FOOTPRINT, PALLET_ORIGIN, base_is_clear

ROOT = Path(__file__).resolve().parents[3]
MAP_PATH = ROOT / "wheel_robot_floor_tags.json"
FLOOR_SIZE = 0.16
PALLET_SIZE = 0.10


def load_tags(path=None):
    data = json.loads(Path(path or MAP_PATH).read_text())
    return data["tags"], data["cameras"]


def quat_matrix(wxyz):
    w, x, y, z = (float(v) for v in wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def upright_image(image):
    """Put row 0 at the top of the picture.

    Isaac writes the camera buffer with row 0 at the bottom. Solving that
    picture as a normal image places the chassis about a metre away and
    turns its heading around, so the navigator drives forward and back.
    """
    return np.ascontiguousarray(np.asarray(image)[::-1])


def pose_agrees(pose, reference, metres=0.20, radians=0.35):
    """True when two chassis poses are the same stop, not opposite headings."""
    if reference is None:
        return True
    distance = math.hypot(pose[0] - reference[0], pose[1] - reference[1])
    heading = abs(math.atan2(math.sin(pose[2] - reference[2]), math.cos(pose[2] - reference[2])))
    return distance <= metres and heading <= radians


def optical_pose(camera):
    """ROS optical pose of a USD camera in ``base_link``.

    The printed-tag solver uses the optical frame: x right, y down, z along
    the lens. That is the USD camera rolled half a turn about its x axis.
    """
    pose = np.eye(4)
    pose[:3, :3] = quat_matrix(camera["quat_wxyz"]) @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = np.asarray(camera["xyz"], dtype=float)
    return pose


def tag_matrix(tag):
    right = np.asarray(tag["right"], dtype=float)
    up = np.asarray(tag["up"], dtype=float)
    normal = np.cross(right, up)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, up, normal])
    pose[:3, 3] = np.asarray(tag["center"], dtype=float)
    return pose


def chassis_at_tag(tag_x, tag_y, heading, reach):
    """Chassis pose whose rear floor camera looks at ``(tag_x, tag_y)``."""
    return (
        float(tag_x) + reach * math.cos(heading),
        float(tag_y) + reach * math.sin(heading),
        float(heading),
    )


def park_goals():
    """One stop per stacker park, in drive order. Pickup is first."""
    stops = []
    for index, (name, x, y, heading) in enumerate(_stops()):
        slot = -1 if name == "pickup" else index
        stops.append(Stop(name=name, x=float(x), y=float(y), yaw=float(heading), slot=slot, layer=0))
    return stops


def grid_goals(tags=None):
    """A clear pose looking at each floor grid tag, yaw chosen after arrival."""
    if tags is None:
        tags, _cameras = load_tags()
    reach = floor_ahead_distance()
    headings = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)
    goals = []
    for tag in tags:
        if tag.get("kind") != "grid":
            continue
        center = tag["center"]
        for heading in headings:
            x, y, yaw = chassis_at_tag(center[0], center[1], heading, reach)
            if base_is_clear((x, y, yaw)):
                goals.append(
                    Stop(name=f"tag_{tag['id']}", x=x, y=y, yaw=yaw, slot=int(tag["id"]), layer=-1)
                )
                break
    return goals


def printed_tour(include_grid=True, limit=0, path=None):
    """Parks, then grid tags, then back to the pickup.

    ``limit`` keeps the first goals and still finishes at the pickup.
    Zero visits every goal.
    """
    tags, _cameras = load_tags(path)
    parks = park_goals()
    goals = list(parks)
    if include_grid:
        goals.extend(grid_goals(tags))
    if limit > 0:
        goals = goals[: int(limit)]
    pickup = parks[0]
    if goals[-1].name != "pickup":
        goals.append(pickup)
    return goals


def base_from_tag(tag, camera_tag, camera_in_base):
    """Chassis ``(x, y, yaw)`` from one tag seen by ``camera_in_base``."""
    world_base = tag_matrix(tag) @ np.linalg.inv(camera_tag) @ np.linalg.inv(camera_in_base)
    rotation = world_base[:3, :3]
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return (float(world_base[0, 3]), float(world_base[1, 3]), yaw)


def pallet_pose_from_tag(tag, world_tag):
    """Pallet origin pose implied by a measured tag pose in the world."""
    nominal = tag_matrix(tag)
    origin = np.eye(4)
    origin[0, 3], origin[1, 3] = PALLET_ORIGIN
    tag_in_pallet = np.linalg.inv(origin) @ nominal
    return world_tag @ np.linalg.inv(tag_in_pallet)


def pallet_center():
    return (
        PALLET_ORIGIN[0] + PALLET_FOOTPRINT[0] / 2.0,
        PALLET_ORIGIN[1] + PALLET_FOOTPRINT[1] / 2.0,
    )
