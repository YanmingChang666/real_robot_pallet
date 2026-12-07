"""Calibrate the head D435 against the chassis camera with wall + floor AprilTags.

Pure Python + NumPy + OpenCV (no ROS), so it is tested offline.

What is solved
    Y = waist_yaw_Link -> d435 optical frame (fixed: the camera's mount).
At run time   base_link -> d435 = torso_chain(joints) @ Y,   so waist motion is followed.

Known
    base_link -> chassis camera (optical), from the tag map; intrinsics of both
    cameras; the torso chain (urdf_chain.Chain) and the joint values of each capture.

Model (bundle adjustment on pixel corners)
    world   = the frame of one wall tag (the anchor)
    B_c     = world -> base_link of capture c          (6 dof, unknown)
    W_k     = world -> tag k                            (6 dof, unknown; anchor fixed)
    chassis camera sees tag k:  inv(B_c @ base_T_front) @ W_k
    D435 sees tag k:            inv(B_c @ F(q_c) @ Y)  @ W_k
Wall tags seen by both cameras tie Y to the chassis camera directly; floor tags
test the D435 at its working 45-degree look. Tag positions are solved too, so
nothing on the wall or the floor has to be measured.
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
    eigvals, eigvecs = np.linalg.eigh(quats.T @ quats)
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
    """Everything a solve needs. ``cameras[name] = {"K": 3x3, "D": array}``."""

    cameras: dict
    base_T_front: np.ndarray
    tag_sizes: dict
    wall_ids: list
    captures: list = field(default_factory=list)
    chain_urdf: str = ""

    # JSON round trip -------------------------------------------------------------
    def to_json(self):
        return {
            "version": 1,
            "cameras": {k: {"K": np.asarray(v["K"]).tolist(), "D": np.asarray(v.get("D", np.zeros(5))).tolist()} for k, v in self.cameras.items()},
            "base_T_front": np.asarray(self.base_T_front).tolist(),
            "tag_sizes": {str(k): float(v) for k, v in self.tag_sizes.items()},
            "wall_ids": [int(i) for i in self.wall_ids],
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
        session = cls(
            cameras={k: {"K": np.array(v["K"]), "D": np.array(v["D"])} for k, v in data["cameras"].items()},
            base_T_front=np.array(data["base_T_front"]),
            tag_sizes={int(k): float(v) for k, v in data["tag_sizes"].items()},
            wall_ids=[int(i) for i in data["wall_ids"]],
            chain_urdf=data.get("chain_urdf", ""),
        )
        for c in data["captures"]:
            obs = [Observation(o["camera"], int(o["tag"]), np.array(o["corners"], float)) for o in c["observations"]]
            session.captures.append(Capture(dict(c["joints"]), obs, c.get("stamp", 0.0), c.get("label", "")))
        return session


# -- solver --------------------------------------------------------------------------


class Calibrator:
    """Initial estimate + bundle adjustment for one session."""

    def __init__(self, session, chain):
        self.s = session
        self.chain = chain
        self.F = [chain.transform(c.joints) for c in session.captures]
        self.single = []  # per capture: {(camera, tag): camera_T_tag}
        for c in session.captures:
            solved = {}
            for o in c.observations:
                cam = session.cameras[o.camera]
                result = solve_tag(o.corners, session.tag_sizes[o.tag], cam["K"], cam.get("D"))
                if result is not None:
                    solved[(o.camera, o.tag)] = result[0]
            self.single.append(solved)
        self.Y = None
        self.B = {}
        self.W = {}
        self.anchor = None

    # initial estimate ------------------------------------------------------------
    def initial_mount(self):
        """Y from every tag both cameras saw in the same capture (robust mean)."""
        candidates = []
        for i, solved in enumerate(self.single):
            for (camera, tag), front_T_tag in solved.items():
                if camera != FRONT or (D435, tag) not in solved:
                    continue
                d435_T_tag = solved[(D435, tag)]
                Y = np.linalg.inv(self.F[i]) @ self.s.base_T_front @ front_T_tag @ np.linalg.inv(d435_T_tag)
                candidates.append(Y)
        if not candidates:
            raise ValueError("no capture where both cameras see the same wall tag: move closer (0.9-1.4 m from the wall)")
        Y, inliers = robust_mean_pose(candidates, metres=0.05, radians=math.radians(4.0))
        return Y, len(candidates), inliers

    def initialize(self):
        self.Y, n_pairs, inliers = self.initial_mount()
        counts = {}
        for solved in self.single:
            for (camera, tag) in solved:
                if camera == FRONT and tag in self.s.wall_ids:
                    counts[tag] = counts.get(tag, 0) + 1
        if not counts:
            raise ValueError("the chassis camera never saw a wall tag")
        self.anchor = max(counts, key=lambda t: (counts[t], -t))
        self.W = {self.anchor: np.eye(4)}
        self.B = {}
        changed = True
        while changed:
            changed = False
            for i, solved in enumerate(self.single):
                if i not in self.B:
                    B = self._base_from(i, solved)
                    if B is not None:
                        self.B[i] = B
                        changed = True
                if i in self.B:
                    for (camera, tag), cam_T_tag in solved.items():
                        if tag not in self.W:
                            self.W[tag] = self._camera_pose(i, camera) @ cam_T_tag
                            changed = True
        return {"mount_pairs": n_pairs, "mount_inliers": inliers, "anchor": self.anchor}

    def _camera_pose(self, i, camera):
        if camera == FRONT:
            return self.B[i] @ self.s.base_T_front
        return self.B[i] @ self.F[i] @ self.Y

    def _base_from(self, i, solved):
        guesses = []
        for (camera, tag), cam_T_tag in solved.items():
            if tag not in self.W:
                continue
            world_T_cam = self.W[tag] @ np.linalg.inv(cam_T_tag)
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
            if i not in self.B:
                continue
            for o in self.s.captures[i].observations:
                if o.tag in self.W:
                    obs.append((i, o))
        return obs

    def _project(self, i, o, Y=None, B=None, W=None):
        Y = self.Y if Y is None else Y
        B = self.B[i] if B is None else B
        W = self.W[o.tag] if W is None else W
        cam_pose = B @ self.s.base_T_front if o.camera == FRONT else B @ self.F[i] @ Y
        cam_T_tag = np.linalg.inv(cam_pose) @ W
        rvec = cv2.Rodrigues(cam_T_tag[:3, :3])[0]
        cam = self.s.cameras[o.camera]
        D = cam.get("D")
        pts, _ = cv2.projectPoints(tag_corners(self.s.tag_sizes[o.tag]), rvec, cam_T_tag[:3, 3], cam["K"],
                                   np.zeros(5) if D is None else np.asarray(D, float))
        return pts.reshape(4, 2)

    def _residuals(self, obs, overrides=None):
        overrides = overrides or {}
        out = np.empty(8 * len(obs))
        for n, (i, o) in enumerate(obs):
            out[8 * n: 8 * n + 8] = (
                self._project(i, o, overrides.get("Y"), overrides.get(("B", i)), overrides.get(("W", o.tag))) - o.corners
            ).ravel()
        return out

    @staticmethod
    def _perturb(T, delta):
        out = T.copy()
        out[:3, :3] = T[:3, :3] @ rodrigues(delta[:3])
        out[:3, 3] = T[:3, 3] + delta[3:]
        return out

    def refine(self, captures=None, iterations=40, huber_px=2.0, solve_mount=True):
        """Levenberg-Marquardt on Y, the base poses and the tag poses (anchor fixed)."""
        captures = sorted(self.B) if captures is None else [i for i in captures if i in self.B]
        obs = self._observations(captures)
        blocks = (["Y"] if solve_mount else []) + [("B", i) for i in captures] + [("W", t) for t in sorted(self.W) if t != self.anchor]
        block_obs = {b: [] for b in blocks}
        for n, (i, o) in enumerate(obs):
            if solve_mount and o.camera == D435:
                block_obs["Y"].append(n)
            block_obs[("B", i)].append(n)
            if ("W", o.tag) in block_obs:
                block_obs[("W", o.tag)].append(n)

        def get(b):
            return self.Y if b == "Y" else (self.B[b[1]] if b[0] == "B" else self.W[b[1]])

        def put(b, T):
            if b == "Y":
                self.Y = T
            elif b[0] == "B":
                self.B[b[1]] = T
            else:
                self.W[b[1]] = T

        lam = 1e-3
        r = self._residuals(obs)
        weights = None
        for _ in range(iterations):
            per_obs = np.sqrt((r.reshape(-1, 8) ** 2).mean(axis=1))
            w_obs = np.where(per_obs <= huber_px, 1.0, huber_px / np.maximum(per_obs, 1e-9))
            weights = np.repeat(w_obs, 8)
            cost = float(np.sum(weights * r * r))
            J = np.zeros((len(r), 6 * len(blocks)))
            eps = np.array([1e-6] * 3 + [1e-6] * 3)
            for bi, b in enumerate(blocks):
                rows = block_obs[b]
                if not rows:
                    continue
                sub = [obs[n] for n in rows]
                idx = np.concatenate([np.arange(8 * n, 8 * n + 8) for n in rows])
                base = r[idx]
                T0 = get(b)
                for d in range(6):
                    step = np.zeros(6)
                    step[d] = eps[d]
                    key = b if b == "Y" else b
                    r_new = self._residuals(sub, {key: self._perturb(T0, step)})
                    J[idx, 6 * bi + d] = (r_new - base) / eps[d]
            JW = J * weights[:, None]
            H = J.T @ JW
            g = JW.T @ r
            improved = False
            for _attempt in range(8):
                A = H + lam * np.diag(np.diag(H) + 1e-9)
                try:
                    delta = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                saved = {b: get(b) for b in blocks}
                for bi, b in enumerate(blocks):
                    put(b, self._perturb(saved[b], delta[6 * bi: 6 * bi + 6]))
                r_new = self._residuals(obs)
                if float(np.sum(weights * r_new * r_new)) < cost:
                    r = r_new
                    lam = max(lam / 3.0, 1e-7)
                    improved = True
                    break
                for b in blocks:
                    put(b, saved[b])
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
        """Chassis pose of capture ``i`` from one camera's tags alone (multi-tag PnP)."""
        Y = self.Y if Y is None else Y
        obj, img = [], []
        for o in self.s.captures[i].observations:
            if o.camera != camera or o.tag not in self.W:
                continue
            corners_world = (self.W[o.tag] @ np.c_[tag_corners(self.s.tag_sizes[o.tag]), np.ones(4)].T).T[:, :3]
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
            "position_mm": float(np.linalg.norm(D[:3, 3]) * 1000.0),
            "planar_mm": float(np.linalg.norm(D[:2, 3]) * 1000.0),
            "yaw_deg": abs(yaw),
            "angle_deg": math.degrees(rotation_angle(D[:3, :3])),
            "front_tags": nf,
            "d435_tags": nd,
        }


def calibrate(session, chain, holdout_every=5, log=print):
    """Full solve. Returns the result dict (see :func:`result_json`)."""
    cal = Calibrator(session, chain)
    init = cal.initialize()
    log(f"initial mount from {init['mount_inliers']}/{init['mount_pairs']} shared wall-tag views; anchor tag {init['anchor']}")
    n = len(session.captures)
    held = [i for i in range(n) if holdout_every and n >= 2 * holdout_every and i % holdout_every == holdout_every - 1]
    train = [i for i in range(n) if i not in held]
    fit = cal.refine(train)
    log(f"fit on {len(train)} captures ({fit['observations']} tag views): rms {fit['rms_px']}")
    validation = [a for a in (cal.agreement(i) for i in held if i in cal.B) if a]
    train_check = [a for a in (cal.agreement(i) for i in train if i in cal.B) if a]
    # Spread of the mount: one Y per capture with everything else fixed.
    spread = []
    for i in train:
        if i not in cal.B:
            continue
        guesses = []
        for (camera, tag), d435_T_tag in cal.single[i].items():
            if camera == D435 and tag in cal.W:
                guesses.append(np.linalg.inv(cal.B[i] @ cal.F[i]) @ cal.W[tag] @ np.linalg.inv(d435_T_tag))
        if guesses:
            spread.append(pose_delta(cal.Y, robust_mean_pose(guesses)[0]))
    joints = {name: [min(c.joints.get(name, 0.0) for c in session.captures), max(c.joints.get(name, 0.0) for c in session.captures)]
              for name in chain.names}
    return result_json(cal, fit, validation, train_check, spread, joints, held)


def _stats(rows, key):
    values = sorted(r[key] for r in rows)
    if not values:
        return None
    return {"median": round(values[len(values) // 2], 3), "max": round(values[-1], 3)}


def result_json(cal, fit, validation, train_check, spread, joints, held):
    Y = cal.Y
    q = quat_from_matrix(Y[:3, :3])
    rpy = (
        math.degrees(math.atan2(Y[2, 1], Y[2, 2])),
        math.degrees(-math.asin(max(-1.0, min(1.0, Y[2, 0])))),
        math.degrees(math.atan2(Y[1, 0], Y[0, 0])),
    )
    return {
        "version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parent": cal.chain.tip,
        "child": "d435_optical",
        "chain_root": cal.chain.root,
        "chain_joints": cal.chain.names,
        "xyz": [round(float(v), 6) for v in Y[:3, 3]],
        "quat_xyzw": [round(float(v), 8) for v in q],
        "rpy_deg": [round(v, 4) for v in rpy],
        "matrix": np.round(Y, 8).tolist(),
        "captures": len(cal.s.captures),
        "held_out": held,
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
        "tags": {str(k): np.round(v, 8).tolist() for k, v in cal.W.items()},
        "base_T_front": np.asarray(cal.s.base_T_front).tolist(),
    }


def load_mount(path):
    """``(Y 4x4, result dict)`` from a calibration file."""
    with open(path) as handle:
        data = json.load(handle)
    return np.array(data["matrix"], float), data


def check(session, chain, result, max_planar_mm=10.0, max_yaw_deg=0.3):
    """Daily check: with the stored mount and tag poses, do both cameras put the chassis in the same place?"""
    cal = Calibrator(session, chain)
    cal.Y = np.array(result["matrix"], float)
    cal.W = {int(k): np.array(v, float) for k, v in result["tags"].items()}
    cal.anchor = int(result["anchor_tag"])
    rows = []
    for i in range(len(session.captures)):
        front, _ = cal.base_from_camera(i, FRONT)
        if front is None:
            continue
        cal.B[i] = front
        a = cal.agreement(i)
        if a:
            rows.append(a)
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
