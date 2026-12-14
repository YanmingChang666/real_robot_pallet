"""Chassis pose (x, y, yaw) at a stop from tags that may be cut by the image border.

The tag detector needs all four corners of a tag. At the pickup the chassis
camera stands about 0.2 m from the stand, so a tag on the container is often
only partly in the image, and the detector returns nothing. This module uses
what is known instead of decoding:

* which tag should be in view, its size, quiet zone and pose in the map;
* its 36h11 code: the black / white pattern of every cell;
* the camera lens (K, D) and its mount on ``base_link``;
* the chassis stands on the floor, so only x, y and yaw are unknown, and the
  navigator stopped within a few centimetres of the stop.

For a candidate chassis pose every tag's pattern is projected into the
undistorted image, and the part that falls inside the image is compared with
the pixels (normalized cross-correlation, so lighting and contrast do not
matter). The pose with the best match is searched around the prior: a grid,
then a local refinement, both coarse-to-fine in blur so the match has a wide
basin. Visible cells of a tag cut by the border count as much as those of a
complete one, which "completes" the tag from its known layout.

A tag the detector does find gives the starting pose (planar PnP).
``solve_cameras`` scores several views (chassis front + head D435) for one pose.

    aligner = StopAligner(K, D, (width, height), base_T_camera, tags)
    result = aligner.solve(gray, prior=(x, y, yaw))
    result = solve_cameras([CameraView(front, gray_f, det_f, "front"),
                            CameraView(d435, gray_d, det_d, "d435")], prior)
    result.pose, result.score, result.sigma, result.tags

Notes on what one camera can and cannot tell:
* distance to the tag plane and the sideways offset are sharp (scale and
  position of the cells);
* yaw and sideways offset trade against each other a little when the tag
  plane is close and straight ahead (a 1 deg yaw looks almost like a sideways
  shift). The returned ``sigma`` shows it; a yaw prior (odometry, the D435's
  floor tags) or a second tag at another bearing removes it.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# NCC * samples / NOISE is used as a log-likelihood. Set from synthetic runs so the
# reported sigma covers the errors seen (blur, lighting, lens); it also sets how much
# a yaw prior counts against the image.
NOISE = 0.8
CELLS = 8  # 36h11: 6x6 code plus a one-cell black border; the tag size is this square


def marker_cells(tag_id):
    """8 x 8 array, 1 = white, 0 = black (outer ring black), row 0 at the top of the printed tag."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "generateImageMarker"):
        image = cv2.aruco.generateImageMarker(dictionary, int(tag_id), CELLS)
    else:
        image = cv2.aruco.drawMarker(dictionary, int(tag_id), CELLS)
    return (np.asarray(image) > 127).astype(np.float32)


def lens_valid_radius(D, min_slope=0.5, limit=2.0):
    """Largest undistorted radius (normalized) where the radial model still spreads the image.

    A plumb_bob fit from central samples can fold back toward the edges (the
    real front_cam: r_d peaks near r = 0.6, the corners are at 0.74). Pixels
    beyond the fold cannot be undistorted, so samples there are not used.
    """
    if D is None:
        return limit
    k1, k2 = float(D[0]), float(D[1])
    k3 = float(D[4]) if len(D) > 4 else 0.0
    r = 0.0
    while r < limit:
        slope = 1 + 3 * k1 * r ** 2 + 5 * k2 * r ** 4 + 7 * k3 * r ** 6
        if slope < min_slope:
            return r
        r += 0.005
    return limit


def chassis_matrix(x, y, yaw, z=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.eye(4)
    out[:2, :2] = [[c, -s], [s, c]]
    out[:3, 3] = (x, y, z)
    return out


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class TagModel:
    """One map tag: ``center``, ``right`` (+u, image right when facing it), ``up`` (+v) in world."""

    tag_id: int
    size: float
    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    quiet: float = 0.0  # white margin outside the black square, metres

    @classmethod
    def from_map(cls, entry, quiet=None):
        size = float(entry["size"])
        if quiet is None:
            # printed layouts: floor 160 on 200 mm, pallet 100 on 125 mm -> one eighth of a side each way
            quiet = float(entry.get("quiet_zone", size / 8.0))
        return cls(int(entry["id"]), size, np.asarray(entry["center"], float), np.asarray(entry["right"], float),
                   np.asarray(entry["up"], float), quiet)


class _Template:
    """Samples of one tag's pattern on its plane, blurred by ``sigma`` cells."""

    def __init__(self, tag, per_cell=4, resolution=32):
        self.tag = tag
        cell = tag.size / CELLS
        margin = tag.quiet
        cells = marker_cells(tag.tag_id)
        pad = int(round(margin / cell * resolution))
        image = np.ones((CELLS * resolution + 2 * pad, CELLS * resolution + 2 * pad), np.float32)
        image[pad:pad + CELLS * resolution, pad:pad + CELLS * resolution] = np.kron(cells, np.ones((resolution, resolution),
                                                                                                    np.float32))
        self._image, self._pad, self._res, self._cell = image, pad, resolution, cell
        # samples on the plane: u to the right, v up, metres from the centre
        half = tag.size / 2.0 + margin
        step = cell / per_cell
        axis = np.arange(-half + step / 2.0, half, step)
        u, v = np.meshgrid(axis, axis)
        self.uv = np.stack([u.ravel(), v.ravel()], 1)
        self.world = (tag.center[None, :] + self.uv[:, :1] * tag.right[None, :] + self.uv[:, 1:] * tag.up[None, :])
        # inside the black square: what "visible fraction" counts
        self.inside = (np.abs(self.uv) <= tag.size / 2.0).all(1)
        # 2 x 2 cell blocks (quiet zone included): the match is normalized per block, so
        # smooth lighting changes across the tag (shading, a lamp to one side) cancel out
        block = np.floor((self.uv + half) / (2.0 * cell)).astype(int)
        side = int(block.max()) + 1
        self.block = block[:, 1] * side + block[:, 0]
        self.blocks = side * side
        self._values = {}

    def values(self, sigma_cells):
        key = round(sigma_cells, 3)
        if key not in self._values:
            image = self._image
            if sigma_cells > 0:
                image = cv2.GaussianBlur(image, (0, 0), sigma_cells * self._res)
            # plane (u, v) -> template pixel (column, row); row 0 at the top (v = +half)
            half = self.tag.size / 2.0
            col = (self.uv[:, 0] + half) / self._cell * self._res + self._pad - 0.5
            row = (half - self.uv[:, 1]) / self._cell * self._res + self._pad - 0.5
            self._values[key] = cv2.remap(image, col.astype(np.float32).reshape(-1, 1),
                                          row.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE).ravel()
        return self._values[key]


def _block_ncc(a, b, ids, count, min_samples=6):
    """Mean of per-block NCC (weighted by samples) over blocks where the pattern has contrast."""
    n = np.bincount(ids, minlength=count).astype(float)
    sa, sb = np.bincount(ids, a, count), np.bincount(ids, b, count)
    saa, sbb, sab = np.bincount(ids, a * a, count), np.bincount(ids, b * b, count), np.bincount(ids, a * b, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        va = saa - sa * sa / n
        vb = sbb - sb * sb / n
        cov = sab - sa * sb / n
        use = (n >= min_samples) & (vb > 1e-3 * n) & (va > 1e-6)
        if not use.any():
            return -1.0
        ncc = cov[use] / np.sqrt(va[use] * vb[use])
    return float((ncc * n[use]).sum() / n[use].sum())


@dataclass
class TagScore:
    tag_id: int
    visible: float  # share of the black square inside the image
    ncc: float
    samples: int
    camera: str = ""


@dataclass
class StopResult:
    ok: bool
    pose: tuple  # (x, y, yaw) of base_link in the world
    score: float  # sample-weighted NCC over the tags used
    sigma: tuple = (math.inf, math.inf, math.inf)  # rough 1-sigma (m, m, rad) from the match curvature
    tags: list = field(default_factory=list)
    why: str = ""


class StopAligner:
    """Planar chassis pose from tag patterns, whole or cut by the image border."""

    def __init__(self, K, D, size, base_T_camera, tags, base_z=0.0, min_visible=0.15, min_ncc=0.55, occluders=()):
        self.K = np.asarray(K, float)
        self.D = None if D is None else np.asarray(D, float)
        self.width, self.height = int(size[0]), int(size[1])
        self.base_T_camera = np.asarray(base_T_camera, float)
        self.base_z = base_z
        self.min_visible = min_visible
        self.min_ncc = min_ncc
        self.templates = [_Template(t) for t in tags]
        if self.D is not None and np.any(np.abs(self.D) > 0):
            self._maps = cv2.initUndistortRectifyMap(self.K, self.D, None, self.K, (self.width, self.height), cv2.CV_32FC1)
        else:
            self._maps = None
        self.max_radius = lens_valid_radius(self.D)
        # axis-aligned boxes (lo xyz, hi xyz) in the world that hide what is behind them
        self.occluders = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in occluders]

    # -- images -------------------------------------------------------------------

    def undistort(self, gray):
        gray = np.asarray(gray)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        if self._maps is not None:
            gray = cv2.remap(gray, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        return gray

    # -- projection -----------------------------------------------------------------

    def _project(self, pose, points):
        world_T_camera = chassis_matrix(*pose, z=self.base_z) @ self.base_T_camera
        camera_T_world = np.linalg.inv(world_T_camera)
        p = points @ camera_T_world[:3, :3].T + camera_T_world[:3, 3]
        z = p[:, 2]
        front = z > 0.03
        zs = np.where(front, z, 1.0)
        px = self.K[0, 0] * p[:, 0] / zs + self.K[0, 2]
        py = self.K[1, 1] * p[:, 1] / zs + self.K[1, 2]
        inside = front & (px >= 1.0) & (px <= self.width - 2.0) & (py >= 1.0) & (py <= self.height - 2.0)
        # where the lens model holds: beyond it undistorted pixels are wrong (see lens_valid_radius)
        radius = np.hypot(p[:, 0] / zs, p[:, 1] / zs)
        inside &= radius <= self.max_radius
        if self.occluders and inside.any():
            inside &= ~self._hidden(world_T_camera[:3, 3], points, inside)
        return px, py, inside

    def _hidden(self, eye, points, mask):
        """Points whose line of sight crosses an occluder box (the tag's own face excepted)."""
        hidden = np.zeros(len(points), bool)
        idx = np.nonzero(mask)[0]
        d = points[idx] - eye
        for lo, hi in self.occluders:
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - eye) / d
                t2 = (hi - eye) / d
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            # blocked if the segment enters the box well before reaching the point (5 mm slack)
            length = np.linalg.norm(d, axis=1)
            hit = (tmax >= tmin) & (tmax > 0) & (tmin < 1.0 - 0.005 / np.maximum(length, 1e-6))
            hidden[idx[hit]] = True
        return hidden

    def expected(self, pose):
        """Tags whose black square should be at least ``min_visible`` in the image at ``pose``."""
        out = []
        for template in self.templates:
            _px, _py, inside = self._project(pose, template.world)
            visible = float(inside[template.inside].mean())
            if visible >= self.min_visible:
                out.append((template, visible))
        return out

    def _score(self, pose, images, sigma, templates):
        """Sample-weighted NCC over ``templates`` and the per-tag scores."""
        image = images[sigma]
        total_n, total = 0, 0.0
        details = []
        for template in templates:
            px, py, inside = self._project(pose, template.world)
            n = int(inside.sum())
            visible = float(inside[template.inside].mean())
            if n < 30 or visible < self.min_visible:
                details.append(TagScore(template.tag.tag_id, visible, -1.0, n))
                continue
            a = cv2.remap(image, px[inside].astype(np.float32).reshape(-1, 1), py[inside].astype(np.float32).reshape(-1, 1),
                          cv2.INTER_LINEAR).ravel().astype(np.float64)
            b = template.values(sigma)[inside].astype(np.float64)
            ncc = _block_ncc(a, b, template.block[inside], template.blocks)
            details.append(TagScore(template.tag.tag_id, visible, ncc, n))
            total += ncc * n
            total_n += n
        return (total / total_n if total_n else -1.0), details

    # -- solve ----------------------------------------------------------------------

    def solve(self, gray, prior, search=(0.04, 0.04, math.radians(4.0)), detections=None, tag_sizes=None,
              yaw_prior=None):
        """Best (x, y, yaw) near ``prior``.

        ``detections``: [(id, 4x2 corners)] from the tag detector on the same
        (distorted) image; a whole tag gives the starting pose. ``yaw_prior``:
        (yaw, sigma) from another source, to pin the yaw / sideways trade-off.
        """
        return solve_cameras([CameraView(self, gray, detections, "")], prior, search=search, yaw_prior=yaw_prior)

    def _pivot(self, pose, templates):
        """World (x, y) of the centre of the tag area expected in the image."""
        points = []
        for template in templates:
            _px, _py, inside = self._project(pose, template.world)
            points.append(template.world[inside & template.inside][:, :2])
        points = np.concatenate(points) if points else np.zeros((0, 2))
        if len(points) == 0:
            return np.array(pose[:2], float)
        return points.mean(0)

    @staticmethod
    def _pivot_frame(start, pivot):
        """params (a, b, c) -> pose: base moved by (a, b) in its frame, then turned by c about ``pivot``."""
        x0, y0, yaw0 = start
        c0, s0 = math.cos(yaw0), math.sin(yaw0)

        def to_pose(params):
            a, b, c = params
            bx, by = x0 + c0 * a - s0 * b, y0 + s0 * a + c0 * b
            cc, sc = math.cos(c), math.sin(c)
            dx, dy = bx - pivot[0], by - pivot[1]
            return (pivot[0] + cc * dx - sc * dy, pivot[1] + sc * dx + cc * dy, yaw0 + c)

        return to_pose

    def _cell_pixels(self, pose, templates):
        world_T_camera = chassis_matrix(*pose, z=self.base_z) @ self.base_T_camera
        camera = world_T_camera[:3, 3]
        nearest = min(float(np.linalg.norm(t.tag.center - camera)) for t in templates)
        cell = min(t.tag.size for t in templates) / CELLS
        return self.K[0, 0] * cell / max(nearest, 0.05)

    def _sigma(self, params, to_pose, images, templates, noise, yaw_prior, n_ref,
               h=(0.001, 0.001, math.radians(0.1))):
        """Rough 1-sigma (x, y, yaw) from the curvature of the match (Laplace approximation)."""

        def f(d):
            pose = to_pose(tuple(np.add(params, d)))
            score, _details = self._score(pose, images, 0.12, templates)
            value = score * n_ref / noise
            if yaw_prior is not None:
                value -= 0.5 * (_wrap(pose[2] - yaw_prior[0]) / yaw_prior[1]) ** 2
            return value

        Hm = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                ei, ej = np.eye(3)[i] * h[i], np.eye(3)[j] * h[j]
                Hm[i, j] = (f(ei + ej) - f(ei - ej) - f(-ei + ej) + f(-ei - ej)) / (4 * h[i] * h[j])
        info = -0.5 * (Hm + Hm.T)
        try:
            w, v = np.linalg.eigh(info)
            w = np.clip(w, 1e-6, None)  # a flat direction reads as a huge sigma, not a negative one
            cov_p = (v / w) @ v.T
        except np.linalg.LinAlgError:
            return (math.inf, math.inf, math.inf)
        # params -> pose Jacobian (numeric)
        J = np.zeros((3, 3))
        base = np.array(to_pose(tuple(params)))
        for k in range(3):
            d = np.zeros(3)
            d[k] = 1e-5
            J[:, k] = (np.array(to_pose(tuple(np.add(params, d)))) - base) / 1e-5
        cov = J @ cov_p @ J.T
        return tuple(float(math.sqrt(max(c, 0.0))) for c in np.diag(cov))

    def _seed_from_detections(self, detections, prior, search):
        """Chassis pose from the whole tags the detector found (closest to the prior)."""
        by_id = {t.tag.tag_id: t.tag for t in self.templates}
        best = None
        for tag_id, corners in detections:
            tag = by_id.get(int(tag_id))
            if tag is None:
                continue
            h = tag.size / 2.0
            obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
            dist = np.zeros(5) if self.D is None else self.D
            ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners, float).reshape(4, 2), self.K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            camera_T_tag = np.eye(4)
            camera_T_tag[:3, :3] = cv2.Rodrigues(rvec)[0]
            camera_T_tag[:3, 3] = tvec.reshape(3)
            world_T_tag = np.eye(4)
            world_T_tag[:3, :3] = np.column_stack([tag.right, tag.up, np.cross(tag.right, tag.up)])
            world_T_tag[:3, 3] = tag.center
            world_T_base = world_T_tag @ np.linalg.inv(camera_T_tag) @ np.linalg.inv(self.base_T_camera)
            pose = (float(world_T_base[0, 3]), float(world_T_base[1, 3]),
                    math.atan2(float(world_T_base[1, 0]), float(world_T_base[0, 0])))
            off = (abs(pose[0] - prior[0]), abs(pose[1] - prior[1]), abs(_wrap(pose[2] - prior[2])))
            if off[0] > search[0] * 2 or off[1] > search[1] * 2 or off[2] > search[2] * 2:
                continue
            if best is None or sum(off[:2]) < best[0]:
                best = (sum(off[:2]), pose)
        return None if best is None else best[1]


@dataclass
class CameraView:
    """One camera's image for ``solve_cameras`` (chassis front, head D435, ...)."""

    aligner: StopAligner
    gray: object
    detections: object = None
    name: str = ""


def solve_cameras(views, prior, search=(0.04, 0.04, math.radians(4.0)), yaw_prior=None):
    """Same search as ``StopAligner.solve``, scoring every camera that sees a map tag.

    A tag cut in the chassis camera can still pin the pose if the D435 sees
    floor tags (or more of the same tag). Sample-weighted NCC is summed.
    """
    prior = tuple(float(v) for v in prior)
    views = [v for v in views if v is not None and v.gray is not None]
    if not views:
        return StopResult(False, prior, -1.0, why="no camera image")
    seeded = None
    for view in views:
        if view.detections:
            seeded = view.aligner._seed_from_detections(view.detections, prior, search)
            if seeded is not None:
                break
    if seeded is not None:
        result = _solve_cameras_from(views, prior, seeded, search, yaw_prior)
        if result.ok:
            return result
    return _solve_cameras_from(views, prior, prior, search, yaw_prior)


def _prepare_view(view, start, prior):
    templates = [t for t, _v in view.aligner.expected(start)] or [t for t, _v in view.aligner.expected(prior)]
    if not templates:
        return None
    undistorted = view.aligner.undistort(view.gray)
    cell_px = view.aligner._cell_pixels(start, templates)
    images = {sigma: cv2.GaussianBlur(undistorted, (0, 0), max(0.6, sigma * cell_px)) for sigma in (0.5, 0.25, 0.12)}
    _score, start_details = view.aligner._score(start, images, 0.12, templates)
    n_ref = max(1, sum(d.samples for d in start_details if d.ncc > -1.0))
    return (view.aligner, images, templates, n_ref, view.name, view.aligner.min_ncc)


def _solve_cameras_from(views, prior, start, search, yaw_prior):
    prepared = [row for row in (_prepare_view(view, start, prior) for view in views) if row is not None]
    if not prepared:
        return StopResult(False, start, -1.0, why="no known tag is expected in view at this stop")
    points = [row[0]._pivot(start, row[2]) for row in prepared]
    pivot = np.mean(points, axis=0)
    to_pose = StopAligner._pivot_frame(start, pivot)
    noise = NOISE
    n_ref = sum(row[3] for row in prepared)
    min_ncc = min(row[5] for row in prepared)

    def outside(pose):
        return (abs(pose[0] - prior[0]) > search[0] * 1.25 or abs(pose[1] - prior[1]) > search[1] * 1.25
                or abs(_wrap(pose[2] - prior[2])) > search[2] * 1.25)

    def cost(params, sigma):
        pose = to_pose(params)
        if outside(pose):
            return -math.inf
        value = 0.0
        for aligner, images, templates, n_i, _name, _min in prepared:
            score, _details = aligner._score(pose, images, sigma, templates)
            value += score * n_i / noise
        if yaw_prior is not None:
            value -= 0.5 * (_wrap(pose[2] - yaw_prior[0]) / yaw_prior[1]) ** 2
        return value

    span = search if start == prior else (0.012, 0.012, math.radians(1.5))
    best = (cost((0.0, 0.0, 0.0), 0.5), (0.0, 0.0, 0.0))
    grid = [np.linspace(-span[k], span[k], 9) for k in range(3)]
    for a in grid[0]:
        for b in grid[1]:
            for c in grid[2]:
                value = cost((a, b, c), 0.5)
                if value > best[0]:
                    best = (value, (a, b, c))
    params = best[1]
    for sigma in (0.5, 0.25, 0.12):
        step = [span[0] / 8.0, span[1] / 8.0, span[2] / 8.0]
        current = cost(params, sigma)
        while step[0] > 1e-4 or step[2] > math.radians(0.01):
            improved = False
            for k in range(3):
                for sign in (1.0, -1.0):
                    trial = list(params)
                    trial[k] += sign * step[k]
                    value = cost(tuple(trial), sigma)
                    if value > current:
                        params, current, improved = tuple(trial), value, True
            if not improved:
                step = [v * 0.5 for v in step]
    pose = to_pose(params)
    details, weighted, weight = [], 0.0, 0.0
    for aligner, images, templates, n_i, name, _min in prepared:
        score, cam_details = aligner._score(pose, images, 0.12, templates)
        for item in cam_details:
            item.camera = name
        details.extend(cam_details)
        weighted += score * n_i
        weight += n_i
    score = weighted / weight if weight else -1.0
    sigma = prepared[0][0]._sigma(params, to_pose, prepared[0][1], prepared[0][2], noise, yaw_prior, n_ref)
    used = [d for d in details if d.ncc > -1.0]
    cameras = ",".join(sorted({row[4] or "cam" for row in prepared}))
    if not used:
        return StopResult(False, pose, score, sigma, details, "the tags fell out of the image")
    if score < min_ncc:
        return StopResult(False, pose, score, sigma, details, f"pattern match {score:.2f} < {min_ncc} ({cameras})")
    if outside(pose):
        return StopResult(False, pose, score, sigma, details, "best match is outside the search window")
    return StopResult(True, (pose[0], pose[1], _wrap(pose[2])), score, sigma, details)
