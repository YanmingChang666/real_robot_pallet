"""Chassis pose from printed AprilTags, fused with wheel odometry.

Pure Python and OpenCV, no ROS, so it can be tested offline.

Detection is OpenCV's ``DICT_APRILTAG_36h11`` (already in the system
``python3-opencv``). A tag's own frame is the map's ``right`` / ``up`` /
``right x up`` axes about its centre; OpenCV returns the corners as the
marker image's top-left, top-right, bottom-right, bottom-left, which are
``(-h, +h)``, ``(+h, +h)``, ``(+h, -h)``, ``(-h, -h)`` in that frame.

The filter does not replace odometry. It estimates the correction ``C``
that maps the wheel ``odom`` frame onto the world (``world_T_base =
C * odom_T_base``), like a ``map -> odom`` transform. Its covariance grows
with the distance the wheels report, and each accepted tag pulls it back.
"""

import math

import cv2
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


# -- SE(2) helpers --------------------------------------------------------------


def compose(a, b):
    """``a * b`` for planar poses ``(x, y, yaw)``."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2]))


def interpolate(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, wrap(a[2] + wrap(b[2] - a[2]) * t))


# -- geometry --------------------------------------------------------------------


def quat_matrix(wxyz):
    w, x, y, z = (float(v) for v in wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def camera_in_base(camera):
    """4x4 pose of the camera's OpenCV optical frame (x right, y down, z ahead) in ``base_link``.

    The map stores the USD camera (looks along -Z, image up +Y); the optical
    frame is that rolled half a turn about its X axis.
    """
    pose = np.eye(4)
    pose[:3, :3] = quat_matrix(camera["quat_wxyz"]) @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = np.asarray(camera["xyz"], float)
    return pose


def tag_in_world(tag):
    right = np.asarray(tag["right"], float)
    up = np.asarray(tag["up"], float)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, up, np.cross(right, up)])
    pose[:3, 3] = np.asarray(tag["center"], float)
    return pose


def default_intrinsics(camera):
    """Square pixels from the horizontal field of view (what Isaac renders)."""
    width, height = float(camera["width"]), float(camera["height"])
    fx = (width / 2.0) / math.tan(math.radians(float(camera["hfov_deg"])) / 2.0)
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])


# -- detection -----------------------------------------------------------------------


class Detector:
    """OpenCV tag36h11 detector that works on OpenCV 4.5 (Ubuntu 22.04) and 4.7+."""

    def __init__(self):
        # The default pool deadlocks ArucoDetector.detectMarkers on a live
        # 1280x720 frame: the caller never returns, and the pose topic stays
        # silent. One thread finishes that frame in about a third of a second.
        cv2.setNumThreads(1)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        if hasattr(cv2.aruco, "DetectorParameters_create"):
            params = cv2.aruco.DetectorParameters_create()
        else:
            params = cv2.aruco.DetectorParameters()
        # Corner refinement, measured on a live Isaac D435 frame (pickup, tags
        # at 1.7-2.3 m): AprilTag refinement 1.3-2.5 cm, SUBPIX 1.2-3.6 cm,
        # none 2.2-4.7 cm. Unrefined corners sit inside the black edge, so far
        # tags look small and the range comes out 1-3 % long.
        params.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_APRILTAG", cv2.aruco.CORNER_REFINE_SUBPIX)
        params.cornerRefinementWinSize = 5
        # These two take OpenCV 4.5 from 5 to 21 solved tags on seven rendered
        # views, mostly the far, foreshortened ones.
        params.minCornerDistanceRate = 0.01
        params.perspectiveRemovePixelPerCell = 8
        self._dictionary = dictionary
        self._params = params
        self._detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._detector = cv2.aruco.ArucoDetector(dictionary, params)

    def detect(self, gray):
        """``[(id, corners 4x2)]`` in OpenCV corner order."""
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dictionary, parameters=self._params)
        if ids is None:
            return []
        return [(int(i), np.asarray(c, float).reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def solve_tag(corners, size, K, D=None):
    """``(camera_T_tag 4x4, mean reprojection error px)`` or ``None``."""
    h = float(size) / 2.0
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
    image = np.asarray(corners, float).reshape(4, 2)
    dist = np.zeros(5) if D is None else np.asarray(D, float)
    ok, rvec, tvec = cv2.solvePnP(obj, image, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    error = float(np.linalg.norm(projected.reshape(4, 2) - image, axis=1).mean())
    if not np.isfinite(error) or float(tvec.reshape(3)[2]) <= 0.05:
        return None
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = tvec.reshape(3)
    return pose, error


class TagMeasurement:
    """One floor tag's verdict on where the chassis is."""

    __slots__ = ("tag_id", "pose", "distance", "error_px", "ids", "tilt")

    def __init__(self, tag_id, pose, distance, error_px, ids=None):
        self.tag_id = tag_id
        self.pose = pose  # (x, y, yaw) of base_link in the world
        self.distance = distance  # camera to tag, metres
        self.error_px = error_px
        self.ids = list(ids) if ids is not None else [tag_id]  # tags behind this verdict
        self.tilt = None  # (roll, pitch) of the camera used by refine_planar


def chassis_from_tag(tag, camera_T_tag, base_T_camera):
    world_T_base = tag_in_world(tag) @ np.linalg.inv(camera_T_tag) @ np.linalg.inv(base_T_camera)
    yaw = math.atan2(float(world_T_base[1, 0]), float(world_T_base[0, 0]))
    return (float(world_T_base[0, 3]), float(world_T_base[1, 3]), yaw)


def measure_floor(detections, tags, K, base_T_camera, D=None, max_distance=2.5, max_error_px=2.0):
    """Chassis poses from the floor tags among ``detections``. Returns ``(accepted, rejected)``.

    ``rejected`` holds ``(tag_id, reason)``.
    """
    accepted, rejected = [], []
    for tag_id, corners in detections:
        tag = tags.get(tag_id)
        if tag is None or tag.get("kind") == "pallet":
            continue
        solved = solve_tag(corners, tag["size"], K, D)
        if solved is None:
            rejected.append((tag_id, "no pose"))
            continue
        camera_T_tag, error = solved
        distance = float(np.linalg.norm(camera_T_tag[:3, 3]))
        if distance > max_distance:
            rejected.append((tag_id, f"{distance:.1f} m away"))
            continue
        if error > max_error_px:
            rejected.append((tag_id, f"reprojection {error:.1f} px"))
            continue
        pose = chassis_from_tag(tag, camera_T_tag, base_T_camera)
        accepted.append(TagMeasurement(tag_id, pose, distance, error))
    return accepted, rejected


def _tag_corners_world(tag):
    """The four outer corners in the world, in OpenCV's detection order (see the module docstring)."""
    h = float(tag["size"]) / 2.0
    local = np.array([[-h, h, 0.0, 1.0], [h, h, 0.0, 1.0], [h, -h, 0.0, 1.0], [-h, -h, 0.0, 1.0]])
    return (tag_in_world(tag) @ local.T).T[:, :3]


def _planar(pose, z):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def tilted(base_T_camera, roll, pitch):
    """``base_T_camera`` turned by ``roll`` / ``pitch`` (rad) about base_link's x / y axes, at the camera.

    The lean of the chassis on the floor, or a sag of the torso, shows up in the
    camera as such a turn; the camera stays where it is.
    """
    if not roll and not pitch:
        return base_T_camera
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    out = np.array(base_T_camera, float)
    out[:3, :3] = Rx @ Ry @ out[:3, :3]
    return out


def refine_planar(measurements, detections, tags, K, base_T_camera, D=None, base_height=0.0,
                  iterations=12, huber_px=1.0, tilt=(0.0, 0.0), fit_tilt=False, tilt_sigma=math.radians(0.5)):
    """One chassis pose from every corner of every tag in ``measurements``, jointly.

    Each tag's own 6-DoF solve takes the camera tilt from that one small square,
    which at 1.5-2.5 m is off by a degree or two; through the camera height that
    moves the chassis several centimetres, differently for each tag. Here the
    camera pose is fixed by its mount and the chassis by the floor (base_link at
    ``base_height``), so only ``(x, y, yaw)`` is solved, against all corners at once
    (Gauss-Newton with Huber weights, from the median of the per-tag poses).

    ``tilt``: (roll, pitch) of the camera on top of the mount (see ``tilted``).
    With ``fit_tilt`` it is solved too, pulled towards ``tilt`` with ``tilt_sigma``
    (rad, weighed like one corner off by ``huber_px``): the chassis leans a few
    tenths of a degree differently at every spot of a real floor, about 2 cm on
    the floor through a 1.2 m high camera (bags/nav_20261214_032528: head pitch
    -0.56 deg at the start, +0.24 deg at the pickup). Only tags spread over the
    image pin it; with one small tag the prior keeps it.

    Returns a ``TagMeasurement`` carrying every tag id and ``tilt`` (roll, pitch
    used), or None when there is nothing to fit or the fit does not converge.
    """
    corners = {tag_id: np.asarray(c, float).reshape(4, 2) for tag_id, c in detections}
    used = [m for m in measurements if m.tag_id in corners and m.tag_id in tags]
    if not used:
        return None
    world = np.vstack([_tag_corners_world(tags[m.tag_id]) for m in used])
    image = np.vstack([corners[m.tag_id] for m in used]).ravel()
    dist = np.zeros(5) if D is None else np.asarray(D, float)
    tilt0 = np.array([float(tilt[0]), float(tilt[1])])
    fixed_camera_T_base = np.linalg.inv(tilted(base_T_camera, *tilt0))
    n = 5 if fit_tilt else 3

    def residual(p):
        camera_T_base = np.linalg.inv(tilted(base_T_camera, p[3], p[4])) if fit_tilt else fixed_camera_T_base
        camera_T_world = camera_T_base @ np.linalg.inv(_planar(p[:3], base_height))
        points = (camera_T_world[:3, :3] @ world.T).T + camera_T_world[:3, 3]
        if (points[:, 2] <= 0.05).any():
            return None
        projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, dist)
        r = projected.reshape(-1) - image
        if fit_tilt:
            r = np.concatenate([r, (p[3:5] - tilt0) / tilt_sigma * huber_px])
        return r

    p = np.array([
        float(np.median([m.pose[0] for m in used])),
        float(np.median([m.pose[1] for m in used])),
        math.atan2(float(np.median([math.sin(m.pose[2]) for m in used])),
                   float(np.median([math.cos(m.pose[2]) for m in used]))),
    ] + (list(tilt0) if fit_tilt else []))
    steps = np.array([1.0e-4, 1.0e-4, 1.0e-5, 1.0e-5, 1.0e-5])[:n]
    for _ in range(iterations):
        r = residual(p)
        if r is None:
            return None
        J = np.empty((r.size, n))
        for k in range(n):
            q = p.copy()
            q[k] += steps[k]
            rq = residual(q)
            if rq is None:
                return None
            J[:, k] = (rq - r) / steps[k]
        a = np.abs(r)
        w = np.where(a <= huber_px, 1.0, huber_px / np.maximum(a, 1e-12))
        if fit_tilt:
            w[-2:] = 1.0  # the prior is quadratic
        H = J.T @ (J * w[:, None]) + 1e-9 * np.eye(n)
        delta = -np.linalg.solve(H, J.T @ (w * r))
        p = p + delta
        if np.all(np.abs(delta[:2]) < 1e-6) and np.all(np.abs(delta[2:]) < 1e-7):
            break
    r = residual(p)
    if r is None or not np.all(np.isfinite(p)):
        return None
    if fit_tilt:
        r = r[:-2]
    rms = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2.0))
    nearest = min(used, key=lambda m: m.distance)
    out = TagMeasurement(nearest.tag_id, (float(p[0]), float(p[1]), float(wrap(p[2]))), nearest.distance, rms,
                         ids=[m.tag_id for m in used])
    out.tilt = (float(p[3]), float(p[4])) if fit_tilt else (float(tilt0[0]), float(tilt0[1]))
    return out


def consistent(measurements, metres=0.08, radians=0.06):
    """Drop tags that disagree with the median of the frame. Returns ``(kept, dropped)``."""
    if len(measurements) < 3:
        if len(measurements) == 2:
            a, b = measurements
            if math.hypot(a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]) > metres or abs(
                wrap(a.pose[2] - b.pose[2])
            ) > radians:
                # Two that disagree: keep the nearer, it is the more precise.
                near, far = sorted(measurements, key=lambda m: m.distance)
                return [near], [far]
        return list(measurements), []
    mx = float(np.median([m.pose[0] for m in measurements]))
    my = float(np.median([m.pose[1] for m in measurements]))
    myaw = math.atan2(
        float(np.median([math.sin(m.pose[2]) for m in measurements])),
        float(np.median([math.cos(m.pose[2]) for m in measurements])),
    )
    kept, dropped = [], []
    for m in measurements:
        ok = math.hypot(m.pose[0] - mx, m.pose[1] - my) <= metres and abs(wrap(m.pose[2] - myaw)) <= radians
        (kept if ok else dropped).append(m)
    return kept, dropped


def measurement_noise(distance):
    """Standard deviations ``(xy m, yaw rad)`` of one tag at ``distance``."""
    return 0.006 + 0.008 * distance * distance, 0.004 + 0.006 * distance


# -- filter ---------------------------------------------------------------------------


class OdomCorrection:
    """Kalman filter on the world <- odom correction ``C = (x, y, yaw)``."""

    # Odometry drift: variance added per metre driven and per radian turned.
    # Proportional to distance (not to the square of each step), so the
    # growth does not depend on how often odometry arrives: one sigma is
    # 2 cm after 1 m, 2.8 cm after 2 m, and 0.6 deg per metre plus 0.9 deg
    # per radian turned.
    VAR_XY_PER_M = 0.02**2
    VAR_YAW_PER_M = math.radians(0.6) ** 2
    VAR_YAW_PER_RAD = math.radians(0.9) ** 2
    GATE = 16.27  # chi-square, 3 dof, 99.9 %

    def __init__(self):
        self.C = None
        self.P = None
        self.rejected_in_row = 0

    @property
    def initialized(self):
        return self.C is not None

    def reset(self, world_pose, odom_pose, sigma_xy=0.02, sigma_yaw=0.02):
        self.C = compose(world_pose, inverse(odom_pose))
        self.P = np.diag([sigma_xy**2, sigma_xy**2, sigma_yaw**2])
        self.rejected_in_row = 0

    def grow(self, distance, turned):
        """Odometry moved ``distance`` metres and turned ``turned`` radians."""
        if self.P is None:
            return
        var_xy = self.VAR_XY_PER_M * distance
        var_yaw = self.VAR_YAW_PER_M * distance + self.VAR_YAW_PER_RAD * abs(turned)
        self.P = self.P + np.diag([var_xy, var_xy, var_yaw])

    def world(self, odom_pose):
        return compose(self.C, odom_pose)

    def sigma(self):
        """``(position m, yaw rad)`` one-sigma of the correction."""
        if self.P is None:
            return float("inf"), float("inf")
        return math.sqrt(max(self.P[0, 0], self.P[1, 1])), math.sqrt(self.P[2, 2])

    def update(self, measured_world, odom_pose, sigma_xy, sigma_yaw, gate=True):
        """Fuse one chassis pose seen at ``odom_pose``. Returns ``(accepted, nis)``."""
        predicted = compose(self.C, odom_pose)
        innovation = np.array(
            [measured_world[0] - predicted[0], measured_world[1] - predicted[1], wrap(measured_world[2] - predicted[2])]
        )
        c, s = math.cos(self.C[2]), math.sin(self.C[2])
        ox, oy = odom_pose[0], odom_pose[1]
        H = np.array([[1.0, 0.0, -s * ox - c * oy], [0.0, 1.0, c * ox - s * oy], [0.0, 0.0, 1.0]])
        R = np.diag([sigma_xy**2, sigma_xy**2, sigma_yaw**2])
        S = H @ self.P @ H.T + R
        nis = float(innovation @ np.linalg.solve(S, innovation))
        if gate and nis > self.GATE:
            self.rejected_in_row += 1
            return False, nis
        K = self.P @ H.T @ np.linalg.inv(S)
        delta = K @ innovation
        self.C = (self.C[0] + float(delta[0]), self.C[1] + float(delta[1]), wrap(self.C[2] + float(delta[2])))
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
        self.rejected_in_row = 0
        return True, nis


class OdomBuffer:
    """Recent wheel-odometry poses, to look up the pose at an image's stamp."""

    def __init__(self, seconds=3.0):
        self.seconds = seconds
        self.items = []  # (t, (x, y, yaw))

    def add(self, t, pose):
        if self.items and t <= self.items[-1][0]:
            return
        self.items.append((t, pose))
        while self.items and self.items[-1][0] - self.items[0][0] > self.seconds:
            self.items.pop(0)

    def latest(self):
        return self.items[-1] if self.items else None

    def at(self, t, slack=0.25):
        """Pose at ``t``; holds the end values up to ``slack`` s outside the buffer."""
        if not self.items:
            return None
        if t <= self.items[0][0]:
            return self.items[0][1] if self.items[0][0] - t <= slack else None
        if t >= self.items[-1][0]:
            return self.items[-1][1] if t - self.items[-1][0] <= slack else None
        lo, hi = 0, len(self.items) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.items[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (ta, a), (tb, b) = self.items[lo], self.items[hi]
        return interpolate(a, b, (t - ta) / (tb - ta) if tb > ta else 0.0)
