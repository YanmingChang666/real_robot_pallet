"""Marker -> world primitives of the web view (no ROS graph needed)."""

import math
import struct

import numpy as np
import pytest

pytest.importorskip("visualization_msgs")
from geometry_msgs.msg import Point  # noqa: E402
from visualization_msgs.msg import Marker  # noqa: E402

from wheel_robot_apriltag.tile_web_view import (  # noqa: E402
    decimate_mesh,
    load_stl,
    marker_primitives,
    quat_matrix,
    sigma_ellipse,
    urdf_tree,
    urdf_visual_meshes,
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


def _binary_stl(path, triangles):
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 80 + struct.pack("<I", len(triangles)))
        for tri in triangles:
            fh.write(struct.pack("<3f", 0.0, 0.0, 1.0))
            for vertex in tri:
                fh.write(struct.pack("<3f", *vertex))
            fh.write(b"\x00\x00")


def _grid_triangles(n):
    """2 n^2 distinct triangles tiling the unit square in z = 0."""
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (i / n, j / n, 0.0), ((i + 1) / n, j / n, 0.0)
            c, d = ((i + 1) / n, (j + 1) / n, 0.0), (i / n, (j + 1) / n, 0.0)
            tris += [(a, b, c), (a, c, d)]
    return tris


def test_load_stl_binary_and_ascii(tmp_path):
    binary = tmp_path / "m.stl"
    _binary_stl(binary, [((0, 0, 0), (1, 0, 0), (1, 1, 0))])
    verts, faces = load_stl(binary)
    assert verts.shape == (3, 3) and faces.tolist() == [[0, 1, 2]]
    assert np.allclose(verts[1], [1, 0, 0])
    ascii_stl = tmp_path / "a.stl"
    ascii_stl.write_text(
        "solid x\nfacet normal 0 0 1\nouter loop\n"
        "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
        "endloop\nendfacet\nendsolid x\n"
    )
    av, af = load_stl(ascii_stl)
    assert av.shape == (3, 3) and af.tolist() == [[0, 1, 2]]
    assert load_stl(tmp_path / "missing.stl") is None


def test_decimate_mesh_cuts_triangles():
    tris = _grid_triangles(12)  # 288 triangles
    verts = np.asarray([v for t in tris for v in t], float)
    faces = np.arange(len(verts)).reshape(-1, 3)
    v, f = decimate_mesh(verts, faces, 40)
    assert 0 < len(f) <= 40 and f.max() < len(v)
    # A budget above the welded triangle count leaves the mesh intact (only duplicate vertices welded).
    _v2, f2 = decimate_mesh(verts, faces, 10000)
    assert len(f2) == len(tris)


def test_urdf_visual_meshes(tmp_path):
    _binary_stl(tmp_path / "box.stl", [((0, 0, 0), (1, 0, 0), (1, 1, 0))])
    urdf = tmp_path / "r.urdf"
    urdf.write_text(
        '<robot name="r"><link name="base">'
        '<visual><origin xyz="0 0 1" rpy="0 0 0"/>'
        f'<geometry><mesh filename="file://{tmp_path}/box.stl"/></geometry>'
        '<material name=""><color rgba="0.2 0.4 0.6 1"/></material>'
        "</visual></link></robot>"
    )
    model = urdf_visual_meshes(str(urdf), max_tris=160)
    assert set(model) == {"base"}
    verts, faces, color = model["base"][0]
    assert color == [0.2, 0.4, 0.6, 1.0]
    assert np.allclose(np.asarray(verts)[:, 2].min(), 1.0)  # visual origin z = 1 baked into the vertices
    assert isinstance(faces, list) and faces and len(faces[0]) == 3
    assert urdf_visual_meshes("") == {} and urdf_visual_meshes(str(tmp_path / "no.urdf")) == {}
