"""Calibrate the head D435 against the chassis camera: 2 wall + 2 floor AprilTags, chassis moves only.

Pure Python + NumPy + OpenCV (no ROS), so it is tested offline. Layout and
stations: calib_layout.py.

What is solved
    Y = waist_yaw_Link -> d435 optical frame (the camera's mount).
At run time   base_link -> d435 = torso_chain(joints) @ Y.
The waist does not move during calibration, so the result is exact at the
calibrated waist pose (also saved as ``base_T_d435``); other waist poses rely on
the URDF torso chain.

Known
    base_link -> chassis camera (optical), from the tag map; intrinsics of both
    cameras; the torso chain and the joint values of each capture.

Model (bundle adjustment on pixel corners)
    world   = the floor: z = 0 the floor, x / y / yaw fixed by one floor tag (the anchor)
    G       = base_link over the floor: height, roll, pitch    (3 dof, shared by all captures)
    P_c     = chassis pose of capture c on the floor: x, y, yaw (3 dof each)
    B_c     = P_c @ G                                         (the chassis only drives on the floor)
    floor tag k:  flat on the floor, x, y, yaw                (3 dof; anchor fixed)
    wall tag k:   free                                         (6 dof)
    chassis camera sees tag k:  inv(B_c @ base_T_front) @ W_k
    D435 sees tag k:            inv(B_c @ F(q_c) @ Y)  @ W_k
Wall tags seen by both cameras tie Y to the chassis camera in every capture;
floor tags put the D435 over the floor the chassis drives on. Tag positions
are solved too, so nothing on the wall or the floor has to be measured.
The chassis camera's floor views are ignored (it sees the floor at a grazing angle).
"""

import json
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from wheel_robot_apriltag.tag_fusion import solve_tag

FRONT, D435 = "front", "d435"


# -- small pose helpers ----------------------------------------------------------


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def rotation_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def pose_delta(A, B):
    """``(translation m, rotation rad)`` of ``inv(A) @ B``."""
    D = np.linalg.inv(A) @ B
    return float(np.linalg.norm(D[:3, 3])), rotation_angle(D[:3, :3])


def quat_from_matrix(R):
    """(x, y, z, w)."""
    m = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return np.array([x, y, z, w])


def matrix_from_quat(q):
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def average_poses(poses):
    """Mean of 4x4 poses (rotation: principal eigenvector of the quaternions)."""
    quats = np.array([quat_from_matrix(P[:3, :3]) for P in poses])
    quats[quats @ quats[0] < 0] *= -1.0
    _eigvals, eigvecs = np.linalg.eigh(quats.T @ quats)
    q = eigvecs[:, -1]
    out = np.eye(4)
    out[:3, :3] = matrix_from_quat(q / np.linalg.norm(q))
    out[:3, 3] = np.mean([P[:3, 3] for P in poses], axis=0)
    return out


def robust_mean_pose(poses, metres=0.03, radians=math.radians(2.0)):
    """Medoid, then the mean of the poses near it. Returns ``(pose, inliers)``."""
    if len(poses) == 1:
        return poses[0], 1

    def score(i):
        return sum(pose_delta(poses[i], P)[0] + 0.5 * pose_delta(poses[i], P)[1] for P in poses)

    medoid = poses[min(range(len(poses)), key=score)]
    near = [P for P in poses if pose_delta(medoid, P)[0] <= metres and pose_delta(medoid, P)[1] <= radians]
    return average_poses(near or [medoid]), len(near)


def tag_corners(size):
    h = float(size) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def planar(p, z=0.0):
    """4x4 of ``(x, y, yaw)`` at height ``z``."""
    x, y, yaw = (float(v) for v in p)
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def tilt(g):
    """4x4 of ``(height, roll, pitch)``: base_link over the floor, no yaw."""
    z, roll, pitch = (float(v) for v in g)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    T = np.eye(4)
    T[:3, :3] = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    T[2, 3] = z
    return T


def split_planar(T):
    """``(x, y, yaw), (height, roll, pitch)`` with ``T = planar(..) @ tilt(..)``."""
    R = T[:3, :3]
    roll = math.asin(max(-1.0, min(1.0, R[2, 1])))
    pitch = math.atan2(-R[2, 0], R[2, 2])
    Rz = R @ tilt((0.0, roll, pitch))[:3, :3].T
    yaw = math.atan2(Rz[1, 0], Rz[0, 0])
    return np.array([T[0, 3], T[1, 3], yaw]), np.array([T[2, 3], roll, pitch])


def tag_pose(tag):
    """World 4x4 of a targets-file tag (``center``, ``right``, ``up``)."""
    right = np.asarray(tag["right"], float)
    up = np.asarray(tag["up"], float)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, up, np.cross(right, up)])
    T[:3, 3] = np.asarray(tag["center"], float)
    return T


# -- data --------------------------------------------------------------------------


@dataclass
class Observation:
    camera: str  # FRONT or D435
    tag: int
    corners: np.ndarray  # 4x2 pixels, OpenCV corner order


@dataclass
class Capture:
    joints: dict
    observations: list
    stamp: float = 0.0
    label: str = ""

    def seen(self, camera):
        return {o.tag: o for o in self.observations if o.camera == camera}


@dataclass
class Session:
    """Everything a solve needs. ``cameras[name] = {"K": 3x3, "D": array}``.

    ``nominal`` maps tag id -> 4x4 nominal world pose (calibration frame); only the
    anchor floor tag's nominal is used, to put the solved world on the layout.
    """

    cameras: dict
    base_T_front: np.ndarray
    tag_sizes: dict
    wall_ids: list
    floor_ids: list = field(default_factory=list)
    captures: list = field(default_factory=list)
    chain_urdf: str = ""
    nominal: dict = field(default_factory=dict)

    @classmethod
    def from_targets(cls, targets, cameras, base_T_front, chain_urdf=""):
        return cls(
            cameras=cameras,
            base_T_front=np.asarray(base_T_front, float),
            tag_sizes={int(t["id"]): float(t["size"]) for t in targets["tags"]},
            wall_ids=[int(i) for i in targets["wall_ids"]],
            floor_ids=[int(i) for i in targets["floor_ids"]],
            chain_urdf=chain_urdf,
            nominal={int(t["id"]): tag_pose(t) for t in targets["tags"]},
        )

    # JSON round trip -------------------------------------------------------------
    def to_json(self):
        return {
            "version": 2,
            "cameras": {k: {"K": np.asarray(v["K"]).tolist(), "D": np.asarray(v.get("D", np.zeros(5))).tolist()} for k, v in self.cameras.items()},
            "base_T_front": np.asarray(self.base_T_front).tolist(),
            "tag_sizes": {str(k): float(v) for k, v in self.tag_sizes.items()},
            "wall_ids": [int(i) for i in self.wall_ids],
            "floor_ids": [int(i) for i in self.floor_ids],
            "nominal": {str(k): np.asarray(v).tolist() for k, v in self.nominal.items()},
            "chain_urdf": self.chain_urdf,
            "captures": [
                {
                    "stamp": c.stamp,
                    "label": c.label,
                    "joints": {k: float(v) for k, v in c.joints.items()},
                    "observations": [
                        {"camera": o.camera, "tag": int(o.tag), "corners": np.asarray(o.corners).tolist()} for o in c.observations
                    ],
                }
                for c in self.captures
            ],
        }

    @classmethod
    def from_json(cls, data):
        sizes = {int(k): float(v) for k, v in data["tag_sizes"].items()}
        wall = [int(i) for i in data["wall_ids"]]
        session = cls(
            cameras={k: {"K": np.array(v["K"]), "D": np.array(v["D"])} for k, v in data["cameras"].items()},
            base_T_front=np.array(data["base_T_front"]),
            tag_sizes=sizes,
            wall_ids=wall,
            floor_ids=[int(i) for i in data.get("floor_ids", [t for t in sizes if t not in wall])],
            chain_urdf=data.get("chain_urdf", ""),
            nominal={int(k): np.array(v, float) for k, v in data.get("nominal", {}).items()},
        )
        for c in data["captures"]:
            obs = [Observation(o["camera"], int(o["tag"]), np.array(o["corners"], float)) for o in c["observations"]]
            session.captures.append(Capture(dict(c["joints"]), obs, c.get("stamp", 0.0), c.get("label", "")))
        return session


# -- solver --------------------------------------------------------------------------


class Calibrator:
    """Initial estimate + bundle adjustment for one session (planar chassis)."""

    def __init__(self, session, chain):
        self.s = session
        self.chain = chain
        self.F = [chain.transform(c.joints) for c in session.captures]
        self.single = []  # per capture: {(camera, tag): camera_T_tag}
        for c in session.captures:
            solved = {}
            for o in self._usable(c.observations):
                cam = session.cameras[o.camera]
                result = solve_tag(o.corners, session.tag_sizes[o.tag], cam["K"], cam.get("D"))
                if result is not None:
                    solved[(o.camera, o.tag)] = result[0]
            self.single.append(solved)
        self.Y = None
        self.G = None  # (height, roll, pitch)
        self.P = {}  # capture -> (x, y, yaw)
        self.W = {}  # wall tag -> 4x4, floor tag -> (x, y, yaw)
        self.anchor = None

    def _usable(self, observations):
        """Skip the chassis camera's grazing floor views and tags not in the layout."""
        return [o for o in observations if o.tag in self.s.tag_sizes and not (o.camera == FRONT and self.is_floor(o.tag))]

    def is_floor(self, tag):
        return tag in self.s.floor_ids

    # poses ------------------------------------------------------------------------
    def base(self, i, G=None, P=None):
        return planar(self.P[i] if P is None else P) @ tilt(self.G if G is None else G)

    @property
    def B(self):
        return {i: self.base(i) for i in self.P}

    def tag_matrix(self, tag, value=None):
        value = self.W[tag] if value is None else value
        return planar(value) if self.is_floor(tag) else value

    def tag_matrices(self):
        return {t: self.tag_matrix(t) for t in self.W}

    def _camera_pose(self, i, camera, base=None, Y=None):
        base = self.base(i) if base is None else base
        if camera == FRONT:
            return base @ self.s.base_T_front
        return base @ self.F[i] @ (self.Y if Y is None else Y)

    # initial estimate ------------------------------------------------------------
    def initial_mount(self):
        """Y from every wall tag both cameras saw in the same capture (robust mean)."""
        candidates = []
        for i, solved in enumerate(self.single):
            for (camera, tag), front_T_tag in solved.items():
                if camera != FRONT or (D435, tag) not in solved:
                    continue
                d435_T_tag = solved[(D435, tag)]
                candidates.append(np.linalg.inv(self.F[i]) @ self.s.base_T_front @ front_T_tag @ np.linalg.inv(d435_T_tag))
        if not candidates:
            raise ValueError("no capture where both cameras see the same wall tag: "
                             "stand 1.1-1.5 m from the wall, facing it")
        Y, inliers = robust_mean_pose(candidates, metres=0.05, radians=math.radians(4.0))
        return Y, len(candidates), inliers

    def initialize(self):
        self.Y, n_pairs, inliers = self.initial_mount()
        counts = {}
        for solved in self.single:
            for (camera, tag) in solved:
                if camera == D435 and self.is_floor(tag):
                    counts[tag] = counts.get(tag, 0) + 1
        if not counts:
            raise ValueError("the D435 never saw a floor tag: the floor sheets must lie against the baseboard, "
                             "and the chassis 1.1-1.5 m from the wall")
        self.anchor = max(counts, key=lambda t: (counts[t], -t))
        anchor_pose = self.s.nominal.get(self.anchor)
        anchor_pose = np.eye(4) if anchor_pose is None else planar(split_planar(np.asarray(anchor_pose))[0])
        # 6-dof chain: captures and tags propagate from the anchor.
        W6 = {self.anchor: anchor_pose}
        B6 = {}
        changed = True
        while changed:
            changed = False
            for i, solved in enumerate(self.single):
                if i not in B6:
                    B = self._base_from(i, solved, W6)
                    if B is not None:
                        B6[i] = B
                        changed = True
                if i in B6:
                    for (camera, tag), cam_T_tag in solved.items():
                        if tag not in W6:
                            pose = (B6[i] @ self.s.base_T_front) if camera == FRONT else (B6[i] @ self.F[i] @ self.Y)
                            W6[tag] = pose @ cam_T_tag
                            changed = True
        # Planar split: one shared tilt, a planar pose per capture, floor tags flat.
        parts = {i: split_planar(B) for i, B in B6.items()}
        self.G = np.median(np.array([g for _p, g in parts.values()]), axis=0)
        self.P = {i: p for i, (p, _g) in parts.items()}
        self.W = {}
        for tag, T in W6.items():
            self.W[tag] = split_planar(T)[0] if self.is_floor(tag) else T
        return {"mount_pairs": n_pairs, "mount_inliers": inliers, "anchor": self.anchor,
                "captures_placed": len(self.P), "tags": sorted(self.W)}

    def _base_from(self, i, solved, W6):
        guesses = []
        for (camera, tag), cam_T_tag in solved.items():
            if tag not in W6:
                continue
            world_T_cam = W6[tag] @ np.linalg.inv(cam_T_tag)
            if camera == FRONT:
                guesses.append(world_T_cam @ np.linalg.inv(self.s.base_T_front))
            else:
                guesses.append(world_T_cam @ np.linalg.inv(self.F[i] @ self.Y))
        if not guesses:
            return None
        return robust_mean_pose(guesses, metres=0.06, radians=math.radians(4.0))[0]

    # bundle adjustment -------------------------------------------------------------
    def _observations(self, captures):
        obs = []
        for i in captures:
            if i not in self.P:
                continue
            for o in self._usable(self.s.captures[i].observations):
                if o.tag in self.W:
                    obs.append((i, o))
        return obs

    def _project(self, i, o, ov=None):
        ov = ov or {}
        base = self.base(i, ov.get("G"), ov.get(("P", i)))
        cam_pose = self._camera_pose(i, o.camera, base, ov.get("Y"))
        W = self.tag_matrix(o.tag, ov.get(("W", o.tag)))
        cam_T_tag = np.linalg.inv(cam_pose) @ W
        rvec = cv2.Rodrigues(cam_T_tag[:3, :3])[0]
        cam = self.s.cameras[o.camera]
        D = cam.get("D")
        pts, _ = cv2.projectPoints(tag_corners(self.s.tag_sizes[o.tag]), rvec, cam_T_tag[:3, 3], cam["K"],
                                   np.zeros(5) if D is None else np.asarray(D, float))
        return pts.reshape(4, 2)

    def _residuals(self, obs, overrides=None):
        out = np.empty(8 * len(obs))
        for n, (i, o) in enumerate(obs):
            out[8 * n: 8 * n + 8] = (self._project(i, o, overrides) - o.corners).ravel()
        return out

    @staticmethod
    def _step(value, delta):
        if np.ndim(value) == 2:  # 4x4: rotate on the right, translate in the world
            out = value.copy()
            out[:3, :3] = value[:3, :3] @ rodrigues(delta[:3])
            out[:3, 3] = value[:3, 3] + delta[3:]
            return out
        return np.asarray(value, float) + delta

    def _get(self, b):
        if b == "Y":
            return self.Y
        if b == "G":
            return self.G
        return self.P[b[1]] if b[0] == "P" else self.W[b[1]]

    def _put(self, b, value):
        if b == "Y":
            self.Y = value
        elif b == "G":
            self.G = value
        elif b[0] == "P":
            self.P[b[1]] = value
        else:
            self.W[b[1]] = value

    def _dim(self, b):
        return 6 if np.ndim(self._get(b)) == 2 else 3

    def refine(self, captures=None, iterations=40, huber_px=2.0, solve_mount=True):
        """Levenberg-Marquardt on Y, the chassis tilt, the planar poses and the tags (anchor fixed)."""
        captures = sorted(self.P) if captures is None else [i for i in captures if i in self.P]
        obs = self._observations(captures)
        if not obs:
            raise ValueError("nothing to solve: no capture saw a placed tag")
        seen_tags = {o.tag for _i, o in obs}
        blocks = (["Y"] if solve_mount else []) + ["G"] + [("P", i) for i in captures] + \
                 [("W", t) for t in sorted(self.W) if t != self.anchor and t in seen_tags]
        block_obs = {b: [] for b in blocks}
        for n, (i, o) in enumerate(obs):
            if solve_mount and o.camera == D435:
                block_obs["Y"].append(n)
            block_obs["G"].append(n)
            block_obs[("P", i)].append(n)
            if ("W", o.tag) in block_obs:
                block_obs[("W", o.tag)].append(n)
        dims = [self._dim(b) for b in blocks]
        offsets = np.concatenate([[0], np.cumsum(dims)]).astype(int)
        eps = 1e-6
        lam = 1e-3
        r = self._residuals(obs)
        for _ in range(iterations):
            per_obs = np.sqrt((r.reshape(-1, 8) ** 2).mean(axis=1))
            w_obs = np.where(per_obs <= huber_px, 1.0, huber_px / np.maximum(per_obs, 1e-9))
            weights = np.repeat(w_obs, 8)
            cost = float(np.sum(weights * r * r))
            J = np.zeros((len(r), offsets[-1]))
            for bi, b in enumerate(blocks):
                rows = block_obs[b]
                if not rows:
                    continue
                sub = [obs[n] for n in rows]
                idx = np.concatenate([np.arange(8 * n, 8 * n + 8) for n in rows])
                base = r[idx]
                value = self._get(b)
                for d in range(dims[bi]):
                    step = np.zeros(dims[bi])
                    step[d] = eps
                    J[idx, offsets[bi] + d] = (self._residuals(sub, {b: self._step(value, step)}) - base) / eps
            JW = J * weights[:, None]
            H = J.T @ JW
            g = JW.T @ r
            improved = False
            delta = np.zeros(offsets[-1])
            for _attempt in range(8):
                A = H + lam * np.diag(np.diag(H) + 1e-9)
                try:
                    delta = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                saved = {b: self._get(b) for b in blocks}
                for bi, b in enumerate(blocks):
                    self._put(b, self._step(saved[b], delta[offsets[bi]: offsets[bi + 1]]))
                r_new = self._residuals(obs)
                if float(np.sum(weights * r_new * r_new)) < cost:
                    r = r_new
                    lam = max(lam / 3.0, 1e-7)
                    improved = True
                    break
                for b in blocks:
                    self._put(b, saved[b])
                lam *= 10.0
            if not improved or np.max(np.abs(delta)) < 1e-8:
                break
        per_camera = {}
        for camera in (FRONT, D435):
            sel = [n for n, (_, o) in enumerate(obs) if o.camera == camera]
            if sel:
                rr = r.reshape(-1, 8)[sel]
                per_camera[camera] = float(np.sqrt((rr ** 2).mean()))
        return {"observations": len(obs), "rms_px": per_camera}

    # checks ----------------------------------------------------------------------
    def base_from_camera(self, i, camera, Y=None):
        """Chassis pose of capture ``i`` from one camera's tags alone (multi-tag PnP, 6 dof)."""
        Y = self.Y if Y is None else Y
        obj, img = [], []
        for o in self._usable(self.s.captures[i].observations):
            if o.camera != camera or o.tag not in self.W:
                continue
            corners_world = (self.tag_matrix(o.tag) @ np.c_[tag_corners(self.s.tag_sizes[o.tag]), np.ones(4)].T).T[:, :3]
            obj.append(corners_world)
            img.append(o.corners)
        if not obj:
            return None, 0
        obj = np.concatenate(obj)
        img = np.concatenate(img)
        cam = self.s.cameras[camera]
        D = cam.get("D")
        D = np.zeros(5) if D is None else np.asarray(D, float)
        flags = cv2.SOLVEPNP_IPPE if len(obj) == 4 else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(obj, img, cam["K"], D, flags=flags)
        if not ok:
            return None, 0
        if len(obj) > 4:
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, cam["K"], D, rvec, tvec)
        cam_T_world = np.eye(4)
        cam_T_world[:3, :3] = cv2.Rodrigues(rvec)[0]
        cam_T_world[:3, 3] = tvec.reshape(3)
        world_T_cam = np.linalg.inv(cam_T_world)
        if camera == FRONT:
            return world_T_cam @ np.linalg.inv(self.s.base_T_front), len(obj) // 4
        return world_T_cam @ np.linalg.inv(self.F[i] @ Y), len(obj) // 4

    def agreement(self, i, Y=None):
        """How far the D435 puts the chassis from where the chassis camera puts it."""
        front, nf = self.base_from_camera(i, FRONT, Y)
        d435, nd = self.base_from_camera(i, D435, Y)
        if front is None or d435 is None:
            return None
        D = np.linalg.inv(front) @ d435  # in the chassis frame
        yaw = math.degrees(math.atan2(D[1, 0], D[0, 0]))
        return {
            "capture": i,
            "position_mm": float(np.linalg.norm(D[:3, 3]) * 1000.0),
            "planar_mm": float(np.linalg.norm(D[:2, 3]) * 1000.0),
            "yaw_deg": abs(yaw),
            "angle_deg": math.degrees(rotation_angle(D[:3, :3])),
            "front_tags": nf,
            "d435_tags": nd,
        }


def chassis_from_wall(found, nominal, sizes, K, D, base_T_front):
    """Live ``(x, y, yaw)`` of base_link from the chassis camera's wall tags at their nominal poses.

    Good to a few centimetres (the sheets are only roughly placed): enough to steer
    between stations, not part of the solve. With one tag, of IPPE's two mirror
    solutions the one that keeps the chassis level wins.
    """
    obj, img = [], []
    for tag, corners in found.items():
        if tag in nominal:
            obj.append((nominal[tag] @ np.c_[tag_corners(sizes[tag]), np.ones(4)].T).T[:, :3])
            img.append(np.asarray(corners, float).reshape(4, 2))
    if not obj:
        return None
    obj, img = np.concatenate(obj), np.concatenate(img)
    D = np.zeros(5) if D is None else np.asarray(D, float)
    ok, rvecs, tvecs, _err = cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not len(rvecs):
        return None
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        if len(obj) > 4:
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
        cam_T_world = np.eye(4)
        cam_T_world[:3, :3] = cv2.Rodrigues(rvec)[0]
        cam_T_world[:3, 3] = np.asarray(tvec).reshape(3)
        B = np.linalg.inv(cam_T_world) @ np.linalg.inv(base_T_front)
        level = float(B[2, 2])  # base z axis up
        if best is None or level > best[0]:
            best = (level, B)
    return split_planar(best[1])[0]


def station_twist(pose, goal, phase, max_speed=0.10, max_turn=0.25, pos_tol=0.03, yaw_tol=math.radians(1.5)):
    """Slow approach of a station: slide (no yaw), then turn in place. ``(vx, vy, wz, phase)``.

    ``vx``/``vy`` in the base frame. ``phase`` is ``slide``, ``yaw`` or ``done``.
    Swerve wheels settle badly when strafe and yaw mix, so they never do.
    """
    ex, ey = goal[0] - pose[0], goal[1] - pose[1]
    dist = math.hypot(ex, ey)
    eyaw = math.atan2(math.sin(goal[2] - pose[2]), math.cos(goal[2] - pose[2]))
    if phase == "yaw":
        if abs(eyaw) <= yaw_tol:
            if dist <= 1.5 * pos_tol:
                return 0.0, 0.0, 0.0, "done"
            phase = "slide"
        else:
            wz = max(-max_turn, min(max_turn, 1.2 * eyaw))
            return 0.0, 0.0, math.copysign(max(abs(wz), 0.04), eyaw), "yaw"
    if dist <= pos_tol:
        return (0.0, 0.0, 0.0, "done") if abs(eyaw) <= yaw_tol else (0.0, 0.0, 0.0, "yaw")
    c, s = math.cos(pose[2]), math.sin(pose[2])
    fwd, lat = c * ex + s * ey, -s * ex + c * ey
    speed = min(max_speed, max(0.025, 0.8 * dist))
    return fwd / dist * speed, lat / dist * speed, 0.0, "slide"


def coverage(cal, captures):
    """Spread of the chassis stations (from the solved planar poses)."""
    poses = np.array([cal.P[i] for i in captures if i in cal.P])
    if not len(poses):
        return {}
    return {
        "distance_m": [round(float(-poses[:, 0].max()), 3), round(float(-poses[:, 0].min()), 3)],
        "lateral_m": [round(float(poses[:, 1].min()), 3), round(float(poses[:, 1].max()), 3)],
        "yaw_deg": [round(math.degrees(float(poses[:, 2].min())), 2), round(math.degrees(float(poses[:, 2].max())), 2)],
    }


def calibrate(session, chain, holdout_every=4, log=print):
    """Full solve. Returns the result dict (see :func:`result_json`)."""
    cal = Calibrator(session, chain)
    init = cal.initialize()
    log(f"initial mount from {init['mount_inliers']}/{init['mount_pairs']} shared wall-tag views; "
        f"anchor floor tag {init['anchor']}; {init['captures_placed']}/{len(session.captures)} captures placed; tags {init['tags']}")
    n = len(session.captures)
    held = [i for i in range(n) if holdout_every and n >= 2 * holdout_every and i % holdout_every == holdout_every - 1]
    train = [i for i in range(n) if i not in held]
    fit = cal.refine(train)
    log(f"fit on {len(train)} captures ({fit['observations']} tag views): rms {fit['rms_px']}")
    validation = [a for a in (cal.agreement(i) for i in held if i in cal.P) if a]
    train_check = [a for a in (cal.agreement(i) for i in train if i in cal.P) if a]
    # Spread of the mount: one Y per capture from its D435 views, everything else fixed.
    spread = []
    B = cal.B
    for i in train:
        if i not in B:
            continue
        guesses = []
        for (camera, tag), d435_T_tag in cal.single[i].items():
            if camera == D435 and tag in cal.W:
                guesses.append(np.linalg.inv(B[i] @ cal.F[i]) @ cal.tag_matrix(tag) @ np.linalg.inv(d435_T_tag))
        if guesses:
            spread.append(pose_delta(cal.Y, robust_mean_pose(guesses)[0]))
    joints = {name: [min(c.joints.get(name, 0.0) for c in session.captures), max(c.joints.get(name, 0.0) for c in session.captures)]
              for name in chain.names}
    return result_json(cal, fit, validation, train_check, spread, joints, held, coverage(cal, train))


def _stats(rows, key):
    values = sorted(r[key] for r in rows)
    if not values:
        return None
    return {"median": round(values[len(values) // 2], 3), "max": round(values[-1], 3)}


def _rpy(T):
    return [
        round(math.degrees(math.atan2(T[2, 1], T[2, 2])), 4),
        round(math.degrees(-math.asin(max(-1.0, min(1.0, T[2, 0])))), 4),
        round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 4),
    ]


def result_json(cal, fit, validation, train_check, spread, joints, held, cover):
    Y = cal.Y
    q = quat_from_matrix(Y[:3, :3])
    waist = {name: (lo + hi) / 2.0 for name, (lo, hi) in joints.items()}
    base_T_d435 = cal.chain.transform(waist) @ Y
    fixed = all(hi - lo < 0.01 for lo, hi in joints.values())
    return {
        "version": 2,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "planar chassis, fixed waist" if fixed else "planar chassis",
        "parent": cal.chain.tip,
        "child": "d435_optical",
        "chain_root": cal.chain.root,
        "chain_joints": cal.chain.names,
        "xyz": [round(float(v), 6) for v in Y[:3, 3]],
        "quat_xyzw": [round(float(v), 8) for v in q],
        "rpy_deg": _rpy(Y),
        "matrix": np.round(Y, 8).tolist(),
        "waist_fixed": fixed,
        "waist_joints": {k: round(v, 5) for k, v in waist.items()},
        "base_T_d435": np.round(base_T_d435, 8).tolist(),
        "base_T_d435_xyz": [round(float(v), 6) for v in base_T_d435[:3, 3]],
        "base_T_d435_rpy_deg": _rpy(base_T_d435),
        "chassis_on_floor": {
            "height_m": round(float(cal.G[0]), 5),
            "roll_deg": round(math.degrees(float(cal.G[1])), 4),
            "pitch_deg": round(math.degrees(float(cal.G[2])), 4),
        },
        "captures": len(cal.s.captures),
        "held_out": held,
        "coverage": cover,
        "rms_px": {k: round(v, 3) for k, v in fit["rms_px"].items()},
        "validation": {
            "captures": len(validation),
            "planar_mm": _stats(validation, "planar_mm"),
            "yaw_deg": _stats(validation, "yaw_deg"),
            "angle_deg": _stats(validation, "angle_deg"),
        },
        "fit_agreement": {"planar_mm": _stats(train_check, "planar_mm"), "yaw_deg": _stats(train_check, "yaw_deg")},
        "mount_spread": {
            "mm_median": round(sorted(s[0] for s in spread)[len(spread) // 2] * 1000.0, 2) if spread else None,
            "deg_median": round(math.degrees(sorted(s[1] for s in spread)[len(spread) // 2]), 3) if spread else None,
        },
        "joint_ranges": {k: [round(v[0], 4), round(v[1], 4)] for k, v in joints.items()},
        "anchor_tag": int(cal.anchor),
        "wall_ids": [int(t) for t in cal.s.wall_ids],
        "floor_ids": [int(t) for t in cal.s.floor_ids],
        "tags": {str(k): np.round(v, 8).tolist() for k, v in cal.tag_matrices().items()},
        "base_T_front": np.asarray(cal.s.base_T_front).tolist(),
    }


def load_mount(path):
    """``(Y 4x4, result dict)`` from a calibration file."""
    with open(path) as handle:
        data = json.load(handle)
    return np.array(data["matrix"], float), data


def check(session, chain, result, max_planar_mm=10.0, max_yaw_deg=0.3):
    """Daily check: with the stored mount and tag poses, do both cameras put the chassis in the same place?"""
    # Stored tags are all 4x4, so every tag is treated as free; the chassis camera's
    # grazing floor views are still dropped.
    floor = set(result.get("floor_ids", session.floor_ids))
    captures = [Capture(c.joints, [o for o in c.observations if not (o.camera == FRONT and o.tag in floor)], c.stamp, c.label)
                for c in session.captures]
    cal = Calibrator(Session(**{**session.__dict__, "floor_ids": [], "captures": captures}), chain)
    cal.Y = np.array(result["matrix"], float)
    cal.W = {int(k): np.array(v, float) for k, v in result["tags"].items()}
    cal.anchor = int(result["anchor_tag"])
    rows = [a for a in (cal.agreement(i) for i in range(len(captures))) if a]
    if not rows:
        return {"ok": False, "reason": "no capture where both cameras saw calibration tags", "rows": []}
    worst_planar = max(r["planar_mm"] for r in rows)
    worst_yaw = max(r["yaw_deg"] for r in rows)
    ok = worst_planar <= max_planar_mm and worst_yaw <= max_yaw_deg
    return {
        "ok": ok,
        "planar_mm": round(worst_planar, 2),
        "yaw_deg": round(worst_yaw, 3),
        "limits": {"planar_mm": max_planar_mm, "yaw_deg": max_yaw_deg},
        "rows": rows,
    }
