"""AprilTag 36h11 layout and the pose solved from one camera frame.

The detector is the Python binding of AprilTag
(https://github.com/lecrapouille/apriltag), family ``tag36h11``. The marker
images are the same codes OpenCV draws for ``DICT_APRILTAG_36h11`` with a
one-cell black border. That outer black square is ``TAG_SIZE`` metres. A
white cell of quiet zone sits outside it on the physical board.

The camera looks straight up from the chassis. Its optical frame (x right,
y down, z forward) is aligned with ``base_link``, so optical +z is world +z
when the chassis yaw is 0. Each ceiling tag uses the same axes: the pattern
is on the downward face, and solvePnP's tag +z points further up, away from
the camera.
"""

import math

import cv2
import numpy as np

# Outer black square the detector's corners bound: 6x6 code plus one black
# cell of border on every side.
TAG_SIZE = 0.48
TAG_MODULES = 8
TAG_Z = 2.55
# Three by three, covering the pickup and the pallet approaches.
TAG_XS = (-1.20, 0.20, 1.60)
TAG_YS = (0.00, 1.40, 2.80)

# On base_link, just above the chassis mesh (the mesh tops out near 1.45 m).
CAMERA_XYZ = (0.0, 0.0, 1.52)
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
# Isaac's default film width. A 110 degree horizontal view keeps a tag in
# frame from anywhere under the grid.
APERTURE_X = 20.955
HFOV = math.radians(110.0)


def tags():
    """``(id, x, y, z)`` of every ceiling tag, row-major in y then x."""
    found = []
    index = 0
    for y in TAG_YS:
        for x in TAG_XS:
            found.append((index, float(x), float(y), float(TAG_Z)))
            index += 1
    return tuple(found)


TAG_BY_ID = {item[0]: (item[1], item[2], item[3]) for item in tags()}


def focal_length():
    return (APERTURE_X / 2.0) / math.tan(HFOV / 2.0)


def aperture_y():
    return APERTURE_X * IMAGE_HEIGHT / IMAGE_WIDTH


def nominal_intrinsics():
    """``(fx, fy, cx, cy)`` matching the USD camera."""
    focal = focal_length()
    fx = IMAGE_WIDTH * focal / APERTURE_X
    fy = IMAGE_HEIGHT * focal / aperture_y()
    return fx, fy, IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0


def camera_matrix(fx, fy, cx, cy):
    return np.array(
        [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def tag_cells(tag_id):
    """8x8 bitmap of tag ``tag_id``. ``True`` is a black cell.

    Row 0 is the top of the generated image. That corner is tag-frame
    ``(+TAG_SIZE/2, +TAG_SIZE/2)``. The image is generated at 80 pixels so
    each cell is a solid 10 pixel block; other sizes smear the bits.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "generateImageMarker"):
        image = cv2.aruco.generateImageMarker(dictionary, int(tag_id), 80, borderBits=1)
    else:  # OpenCV < 4.7 (Ubuntu 22.04's python3-opencv is 4.5)
        image = cv2.aruco.drawMarker(dictionary, int(tag_id), 80, borderBits=1)
    cells = []
    for row in range(TAG_MODULES):
        bits = []
        for col in range(TAG_MODULES):
            patch = image[row * 10 : (row + 1) * 10, col * 10 : (col + 1) * 10]
            bits.append(bool(int(patch.min()) == 0 and int(patch.max()) == 0))
        cells.append(tuple(bits))
    return tuple(cells)


def cell_center(row, col):
    """Tag-frame xy of one cell. Matches the detector's tag axes."""
    cell = TAG_SIZE / TAG_MODULES
    x = TAG_SIZE / 2.0 - (col + 0.5) * cell
    y = TAG_SIZE / 2.0 - (row + 0.5) * cell
    return x, y


def _object_corners(tag_size):
    half = float(tag_size) / 2.0
    return np.array(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        dtype=np.float64,
    )


def pose_from_corners(corners, matrix, tag_size=TAG_SIZE):
    """Tag pose in the camera optical frame, or ``None`` when it is not usable.

    ``corners`` follow the AprilTag detector order. The returned 4x4 maps
    tag-frame points into the camera frame (``p_camera = R p_tag + t``).
    """
    image = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    obj = _object_corners(tag_size)
    k = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    ok, rvec, tvec = cv2.solvePnP(
        obj, image, k, np.zeros(5), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or float(np.asarray(tvec).reshape(-1)[2]) <= 0.15:
        return None
    projected, _ = cv2.projectPoints(obj, rvec, tvec, k, np.zeros(5))
    error = np.linalg.norm(projected.reshape(-1, 2) - image, axis=1).mean()
    if not np.isfinite(error) or error > 4.0:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    if np.linalg.det(rotation) < 0.5:
        return None
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = tvec.reshape(3)
    return pose


def _yaw_pose(x, y, yaw, z=0.0):
    pose = np.eye(4)
    pose[0, 0] = math.cos(yaw)
    pose[0, 1] = -math.sin(yaw)
    pose[1, 0] = math.sin(yaw)
    pose[1, 1] = math.cos(yaw)
    pose[0, 3] = float(x)
    pose[1, 3] = float(y)
    pose[2, 3] = float(z)
    return pose


def camera_pose_in_base():
    pose = np.eye(4)
    pose[:3, 3] = CAMERA_XYZ
    return pose


def tag_pose_in_world(center):
    pose = np.eye(4)
    pose[0, 3], pose[1, 3], pose[2, 3] = center
    return pose


def base_from_tag(center, camera_tag):
    """Chassis ``(x, y, yaw)`` from one tag's camera pose.

    ``center`` is the tag origin in the world. ``camera_tag`` maps the tag
    frame into the camera.
    """
    world_base = tag_pose_in_world(center) @ np.linalg.inv(camera_tag) @ np.linalg.inv(
        camera_pose_in_base()
    )
    rotation = world_base[:3, :3]
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return (float(world_base[0, 3]), float(world_base[1, 3]), yaw)


def fuse_poses(poses, agree=0.08):
    """Mean of the poses that sit near the median. ``None`` when nothing agrees."""
    if not poses:
        return None
    xs = sorted(pose[0] for pose in poses)
    ys = sorted(pose[1] for pose in poses)
    mid_x = xs[len(xs) // 2]
    mid_y = ys[len(ys) // 2]
    near = [
        pose
        for pose in poses
        if math.hypot(pose[0] - mid_x, pose[1] - mid_y) <= agree
    ]
    if not near:
        return None
    sine = sum(math.sin(pose[2]) for pose in near)
    cosine = sum(math.cos(pose[2]) for pose in near)
    return (
        sum(pose[0] for pose in near) / len(near),
        sum(pose[1] for pose in near) / len(near),
        math.atan2(sine, cosine),
    )


def base_from_detections(detections, matrix):
    """Fused chassis pose from ``(tag_id, corners)`` pairs, or ``None``."""
    solved = []
    for tag_id, corners in detections:
        center = TAG_BY_ID.get(int(tag_id))
        if center is None:
            continue
        camera_tag = pose_from_corners(corners, matrix)
        if camera_tag is None:
            continue
        solved.append(base_from_tag(center, camera_tag))
    return fuse_poses(solved)


def project_tag(base, center, matrix):
    """Image corners of one tag as seen from chassis pose ``base``."""
    world_camera = _yaw_pose(base[0], base[1], base[2], 0.0) @ camera_pose_in_base()
    camera_tag = np.linalg.inv(world_camera) @ tag_pose_in_world(center)
    rotation = camera_tag[:3, :3]
    translation = camera_tag[:3, 3].reshape(3, 1)
    rvec, _ = cv2.Rodrigues(rotation)
    half = TAG_SIZE / 2.0
    bitmap = np.array(
        [
            [half, half, 0.0],
            [-half, half, 0.0],
            [-half, -half, 0.0],
            [half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    image, _ = cv2.projectPoints(bitmap, rvec, translation, matrix, np.zeros(5))
    return image.reshape(-1, 2), camera_tag
