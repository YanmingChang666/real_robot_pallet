#!/usr/bin/env python3
"""Refine the head-D435 tilt and height in calib/d435_calib.json from floor tags in a bag.

Any bag with the D435 images (+ camera_info, /joint_states) of the chassis on the
tile floor will do, e.g. one of tools/tile_nav_real.sh's recordings. Each sampled
frame gets its own chassis pose (x, y, yaw on the floor, base_link at
``--base-height``); one correction of the mount (roll and pitch about
waist_yaw_Link's axes at the camera, and height) is shared by all frames. They are
fitted together to every floor-tag corner (robust least squares).

Only these three are observable while the chassis drives without turning: a shift
or turn of the mount on the floor looks the same as the chassis standing elsewhere.
The planar part stays where tools/import_stereo_calib.py (or calibrate_d435.sh) put it.

  python3 tools/refine_d435_mount.py bags/nav_20261214_032528            # report only
  python3 tools/refine_d435_mount.py bags/nav_20261214_032528 --write    # update calib/d435_calib.json
"""

import argparse
import bisect
import json
import math
import shutil
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_apriltag"))

from wheel_robot_apriltag.d435_calib import _rpy, load_mount, quat_from_matrix  # noqa: E402
from wheel_robot_apriltag.localize import _gray  # noqa: E402
from wheel_robot_apriltag.tag_fusion import Detector, _planar, _tag_corners_world, consistent, measure_floor  # noqa: E402
from wheel_robot_apriltag.tile_map import TileMap  # noqa: E402
from wheel_robot_apriltag.urdf_chain import Chain  # noqa: E402


def _messages(db, topic):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    con = sqlite3.connect(str(db))
    row = con.execute("select id, type from topics where name = ?", (topic,)).fetchone()
    if row is None:
        return []
    kind = get_message(row[1])
    return [(ts, deserialize_message(data, kind))
            for ts, data in con.execute("select timestamp, data from messages where topic_id = ? order by timestamp", (row[0],))]


def _rot(axis, angle):
    return cv2.Rodrigues(np.asarray(axis, float) * angle)[0]


def corrected_mount(mount, d):
    """``d = (dz, droll, dpitch)`` in waist_yaw_Link axes, rotations about the camera origin."""
    dz, droll, dpitch = d
    out = mount.copy()
    out[:3, :3] = _rot([1, 0, 0], droll) @ _rot([0, 1, 0], dpitch) @ mount[:3, :3]
    out[2, 3] += dz
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", help="bag directory or .db3")
    parser.add_argument("--calib", default=str(ROOT / "calib" / "d435_calib.json"))
    parser.add_argument("--map", default="", help="tag map (default: the package's v1 map)")
    parser.add_argument("--image", default="/camera/camera/color/image_raw")
    parser.add_argument("--info", default="/camera/camera/color/camera_info")
    parser.add_argument("--base-height", type=float, default=0.040, help="base_link above the floor (tile_localize base_height)")
    parser.add_argument("--frames", type=int, default=60, help="frames sampled over the bag")
    parser.add_argument("--write", action="store_true", help="write the refined mount (old file to calib/history)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    from scipy.optimize import least_squares

    bag = Path(args.bag)
    db = bag if bag.suffix == ".db3" else sorted(bag.glob("*.db3"))[0]
    tags = TileMap(args.map or None).tags
    mount, result = load_mount(args.calib)
    chain = Chain()
    infos = _messages(db, args.info)
    if not infos:
        sys.exit(f"no {args.info} in {db}")
    K, D = np.array(infos[0][1].k, float).reshape(3, 3), np.array(infos[0][1].d, float)
    joint_msgs = _messages(db, "/joint_states")
    joint_times = [t for t, _ in joint_msgs]

    def joints_at(ts):
        values = {n: 0.0 for n in chain.names}
        if joint_msgs:
            msg = joint_msgs[max(0, bisect.bisect_left(joint_times, ts) - 1)][1]
            values.update({n: float(v) for n, v in zip(msg.name, msg.position) if n in values})
        return values

    images = _messages(db, args.image)
    step = max(1, len(images) // args.frames)
    detector = Detector()
    frames = []
    for ts, msg in images[::step]:
        gray = _gray(msg)
        if gray is None:
            continue
        found = detector.detect(gray)
        tip = chain.transform(joints_at(ts))
        accepted, _ = measure_floor(found, tags, K, tip @ mount, D, max_distance=3.0, max_error_px=3.0)
        kept, _ = consistent(accepted)
        if len(kept) < 2:
            continue
        ids = {m.tag_id for m in kept}
        obs = [(t, np.asarray(c, float).reshape(4, 2)) for t, c in found if t in ids]
        frames.append((tip, obs, np.median([m.pose for m in kept], axis=0)))
    if len(frames) < 5:
        sys.exit(f"only {len(frames)} frames with 2+ floor tags: drive over more of the tile floor")

    def residual(p, fit):
        d = p[:3] if fit else np.zeros(3)
        Y = corrected_mount(mount, d)
        out = []
        for i, (tip, obs, _) in enumerate(frames):
            camera_T_world = np.linalg.inv(_planar(p[3 + 3 * i:6 + 3 * i], args.base_height) @ tip @ Y)
            for tag_id, uv in obs:
                P = _tag_corners_world(tags[tag_id])
                pc = (camera_T_world[:3, :3] @ P.T).T + camera_T_world[:3, 3]
                out.append((cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(4, 2) - uv).ravel())
        return np.concatenate(out)

    p0 = np.concatenate([np.zeros(3)] + [f[2] for f in frames])
    report = {}
    for fit in (False, True):
        sol = least_squares(lambda p: residual(p, fit), p0, loss="huber", f_scale=1.0)
        r = residual(sol.x, fit)
        report[fit] = (math.sqrt(float(np.mean(r ** 2)) * 2.0), sol.x)
    before, after = report[False][0], report[True][0]
    d = report[True][1][:3]
    print(f"{len(frames)} frames, {sum(len(f[1]) for f in frames)} tag views, D435 lens from {args.info}")
    print(f"reprojection rms {before:.2f} px with the mount as is, {after:.2f} px refined")
    print(f"correction: height {d[0] * 1000:+.1f} mm, roll {math.degrees(d[1]):+.2f} deg, pitch {math.degrees(d[2]):+.2f} deg"
          f" (about {math.hypot(d[1], d[2]) * 1.19 * 1000:.0f} mm of chassis shift through a 1.19 m camera height)")
    if not args.write:
        print("report only: --write to update", args.calib)
        return
    Y = corrected_mount(mount, d)
    calib = Path(args.calib)
    history = calib.parent / "history"
    history.mkdir(exist_ok=True)
    shutil.copy(calib, history / f"d435_calib_{time.strftime('%Y%m%d_%H%M%S')}.json")
    waist = {n: float(v) for n, v in (result.get("waist_joints") or {}).items()}
    base_T_d435 = chain.transform({n: waist.get(n, 0.0) for n in chain.names}) @ Y
    result.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "xyz": [round(float(v), 6) for v in Y[:3, 3]],
        "quat_xyzw": [round(float(v), 8) for v in quat_from_matrix(Y[:3, :3])],
        "rpy_deg": _rpy(Y),
        "matrix": np.round(Y, 8).tolist(),
        "base_T_d435": np.round(base_T_d435, 8).tolist(),
        "base_T_d435_xyz": [round(float(v), 6) for v in base_T_d435[:3, 3]],
        "base_T_d435_rpy_deg": _rpy(base_T_d435),
        "refined_from_floor_tags": {
            "bag": str(db), "frames": len(frames), "rms_px_before": round(before, 3), "rms_px_after": round(after, 3),
            "height_mm": round(d[0] * 1000, 2), "roll_deg": round(math.degrees(d[1]), 3),
            "pitch_deg": round(math.degrees(d[2]), 3), "base_height": args.base_height,
        },
    })
    calib.write_text(json.dumps(result, indent=2))
    print(f"wrote {calib} (previous in {history})")


if __name__ == "__main__":
    main()
