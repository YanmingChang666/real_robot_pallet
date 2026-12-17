"""Marker -> world primitives of the web view (no ROS graph needed)."""

import math

import numpy as np
import pytest

pytest.importorskip("visualization_msgs")
from geometry_msgs.msg import Point  # noqa: E402
from visualization_msgs.msg import Marker  # noqa: E402

from wheel_robot_apriltag.tile_web_view import (  # noqa: E402
    marker_primitives,
    quat_matrix,
    sigma_ellipse,
    urdf_tree,
)


def _yaw_T(yaw, x=0.0, y=0.0):
    T = np.eye(4)
    T[:3, :3] = quat_matrix(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    T[:3, 3] = (x, y, 0.0)
    return T


def _marker(kind):
    m = Marker()
    m.type = kind
    m.pose.orientation.w = 1.0
    m.color.r = m.color.a = 1.0
    return m


def test_line_strip_follows_frame():
    m = _marker(Marker.LINE_STRIP)
    m.scale.x = 0.02
    m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=1.0, y=0.0, z=0.0)]
    (prim,) = marker_primitives(m, _yaw_T(math.pi / 2, 2.0, 3.0))
    assert prim["t"] == "line" and not prim["seg"]
    assert prim["p"] == [[2.0, 3.0, 0.0], [2.0, 4.0, 0.0]]


def test_cube_corners_and_winding():
    m = _marker(Marker.CUBE)
    m.pose.position.x = 1.0
    m.scale.x, m.scale.y, m.scale.z = 0.2, 0.4, 0.1
    (prim,) = marker_primitives(m, np.eye(4))
    top = np.array(prim["u"])
    assert np.allclose(top[:, 2], 0.05) and np.allclose(np.array(prim["b"])[:, 2], -0.05)
    assert np.allclose(top[:, 0].min(), 0.9) and np.allclose(top[:, 1].max(), 0.2)
    # Counter-clockwise from above, so the page's back-face test keeps the top face.
    e1, e2 = top[1] - top[0], top[2] - top[1]
    assert np.cross(e1, e2)[2] > 0


def test_arrow_from_pose_and_from_points():
    m = _marker(Marker.ARROW)
    m.scale.x, m.scale.y = 0.5, 0.05
    (a,) = marker_primitives(m, _yaw_T(math.pi))
    assert a["a"] == [0.0, 0.0, 0.0] and np.allclose(a["b"], [-0.5, 0.0, 0.0])
    m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=0.0, y=1.0, z=0.0)]
    (b,) = marker_primitives(m, np.eye(4))
    assert b["b"] == [0.0, 1.0, 0.0]


def test_text_and_unknown_type():
    m = _marker(Marker.TEXT_VIEW_FACING)
    m.text, m.scale.z = "C2", 0.08
    (t,) = marker_primitives(m, np.eye(4))
    assert t["txt"] == "C2" and t["s"] == 0.08
    assert marker_primitives(_marker(Marker.MESH_RESOURCE), np.eye(4)) == []


def test_sigma_ellipse_radius():
    cov = [0.0] * 36
    cov[0], cov[7] = 0.01 ** 2, 0.02 ** 2
    line = sigma_ellipse(np.eye(4), cov, k=3.0)
    pts = np.array(line["p"])
    assert np.isclose(np.abs(pts[:, 0]).max(), 0.03, atol=1e-3)
    assert np.isclose(np.abs(pts[:, 1]).max(), 0.06, atol=1e-3)
    assert sigma_ellipse(np.eye(4), [0.0] * 36) is None


def test_urdf_tree(tmp_path):
    urdf = tmp_path / "r.urdf"
    urdf.write_text('<robot name="r"><link name="a"/><link name="b"/>'
                    '<joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint></robot>')
    assert urdf_tree(str(urdf)) == [("a", "b")]
    assert urdf_tree("") == [] and urdf_tree(str(tmp_path / "missing.urdf")) == []
