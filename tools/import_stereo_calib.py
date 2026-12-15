#!/usr/bin/env python3
"""Turn an embodiedStation camera calibration into the files tile_nav_real.sh loads.

Inputs (calib/, from the embodiedStation calibration tool):
  agv_camera_calib.json        chassis (front) camera lens: K, distortion, image size
  head_camera_calib.json       head D435 lens
  stereo_camera_excalib.json   camera2 (agv) <- camera1 (head): X_agv = R X_head + t (mm)

Outputs (calib/):
  front_cam.yaml                  chassis-camera lens (ROS camera_calibration format)
  d435_cam.yaml                   only with --d435-lens. The RealSense camera_info is the factory
                                  calibration; the embodiedStation fit (k2 1.19, k3 -4.88) folds over
                                  near the image edge and broke 30 % of the tag solves in
                                  bags/nav_20261214_032528 (camera_info: none).
  d435_calib.json                 head-D435 mount on waist_yaw_Link, same format as
                                  tools/calibrate_d435.sh writes

The D435 pose on base_link is base_T_front (the tag map's chassis camera pose, the same
reference tools/calibrate_d435.sh uses) times the stereo transform. The mount on
waist_yaw_Link needs the waist joints at the time the stereo images were taken:
--waist LIFT_M,PITCH_RAD,YAW_RAD (default 0,0,0). A wrong lift only moves the camera
height, not the chassis position on the floor; a wrong pitch or yaw does.

  python3 tools/import_stereo_calib.py                 # waist at 0 when calibrated
  python3 tools/import_stereo_calib.py --waist 0.02,0,0
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "wheel_robot_apriltag"))

from wheel_robot_apriltag import d435_calib as dc  # noqa: E402
from wheel_robot_apriltag.tag_fusion import camera_in_base  # noqa: E402
from wheel_robot_apriltag.urdf_chain import CONFIG_DIR, Chain  # noqa: E402


def lens_yaml(source, name, path):
    data = json.loads(Path(source).read_text())["data"]
    K = np.asarray(data["camera_matrix"], float)
    D = [float(v) for v in data["dist_coefficients"]]
    width, height = int(data["width"]), int(data["height"])
    P = np.hstack([K, np.zeros((3, 1))])
    out = {
        "image_width": width,
        "image_height": height,
        "camera_name": name,
        "camera_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in K.ravel()]},
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {"rows": 1, "cols": len(D), "data": D},
        "rectification_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in np.eye(3).ravel()]},
        "projection_matrix": {"rows": 3, "cols": 4, "data": [float(v) for v in P.ravel()]},
    }
    rms = data.get("calibration_report", {}).get("reprojection_rms_px")
    header = f"# {name} lens from {Path(source).name} ({data.get('calib_date')}, rms {rms:.3f} px)\n"
    path.write_text(header + yaml.safe_dump(out, sort_keys=False))
    return width, height, rms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", default=str(ROOT / "calib"))
    parser.add_argument("--map", default="", help="tag map JSON (default: tools/tag_map.sh's choice, v1)")
    parser.add_argument("--waist", default="0,0,0", help="lift m, pitch rad, yaw rad when the stereo images were taken")
    parser.add_argument("--d435-lens", action="store_true", help="also write d435_cam.yaml (overrides camera_info)")
    args = parser.parse_args()
    calib = Path(args.calib)
    map_path = Path(args.map) if args.map else None
    if map_path is None:
        active = ROOT / "maps" / "ACTIVE_MAP"
        choice = active.read_text().strip() if active.exists() else "v1"
        map_path = {"v1": ROOT / "maps" / "wheel_robot_floor_tags_1x1.json",
                    "v2": ROOT / "maps" / "wheel_robot_floor_tags_1x1_v2.json"}.get(choice, Path(choice))
    cameras = json.loads(map_path.read_text())["cameras"]

    front_size = lens_yaml(calib / "agv_camera_calib.json", "front_cam", calib / "front_cam.yaml")[:2]
    d435_lens = calib / "d435_cam.yaml"
    if args.d435_lens:
        d435_size = lens_yaml(calib / "head_camera_calib.json", "d435", d435_lens)[:2]
    else:
        d435_size = None
        if d435_lens.exists():  # tile_nav_real.sh would load it over camera_info
            (calib / "history").mkdir(exist_ok=True)
            shutil.move(str(d435_lens), str(calib / "history" / f"d435_cam_{time.strftime('%Y%m%d_%H%M%S')}.yaml"))

    stereo = json.loads((calib / "stereo_camera_excalib.json").read_text())["data"]
    scale = 0.001 if stereo.get("translation_unit", "mm") == "mm" else 1.0
    front_T_head = np.eye(4)
    front_T_head[:3, :3] = np.asarray(stereo["camera2_from_camera1_rotation"], float)
    front_T_head[:3, 3] = np.asarray(stereo["camera2_from_camera1_translation"], float) * scale
    base_T_front = camera_in_base(cameras["front_cam"])
    base_T_d435 = base_T_front @ front_T_head

    chain = Chain()
    waist = dict(zip(chain.names, (float(v) for v in args.waist.split(","))))
    mount = np.linalg.inv(chain.transform(waist)) @ base_T_d435
    targets = json.loads((CONFIG_DIR / "calib_targets.json").read_text())
    nominal = dc.Session.from_targets(targets, {}, base_T_front, str(chain.path)).nominal
    nominal_d435 = camera_in_base(cameras["d435"])
    moved, turned = dc.pose_delta(nominal_d435, base_T_d435)
    stereo_rms = stereo.get("calibration_report", {}).get("stereo_reprojection_rms_px")

    result = {
        "version": 2,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "imported: embodiedStation stereo extrinsics on the map's chassis camera pose",
        "source": {"stereo": str(calib / "stereo_camera_excalib.json"), "calib_date": stereo.get("calib_date"),
                   "stereo_rms_px": stereo_rms, "map": str(map_path)},
        "parent": chain.tip,
        "child": "d435_optical",
        "chain_root": chain.root,
        "chain_joints": chain.names,
        "xyz": [round(float(v), 6) for v in mount[:3, 3]],
        "quat_xyzw": [round(float(v), 8) for v in dc.quat_from_matrix(mount[:3, :3])],
        "rpy_deg": dc._rpy(mount),
        "matrix": np.round(mount, 8).tolist(),
        "waist_fixed": True,
        "waist_joints": {k: round(v, 5) for k, v in waist.items()},
        "base_T_d435": np.round(base_T_d435, 8).tolist(),
        "base_T_d435_xyz": [round(float(v), 6) for v in base_T_d435[:3, 3]],
        "base_T_d435_rpy_deg": dc._rpy(base_T_d435),
        "base_T_front": base_T_front.tolist(),
        "rms_px": {"stereo": stereo_rms},
        "captures": stereo.get("calibration_report", {}).get("used_sample_count"),
        "validation": {"captures": 0},
        "validation_ok": None,
        # The daily check and the watch view compare against these: the sheets' nominal poses.
        "anchor_tag": int(sorted(targets["wall_ids"])[0]),
        "wall_ids": [int(t) for t in targets["wall_ids"]],
        "floor_ids": [int(t) for t in targets["floor_ids"]],
        "tags": {str(k): np.round(v, 8).tolist() for k, v in nominal.items()},
        "intrinsics_source": {"front": str(calib / "front_cam.yaml"),
                              "d435": str(d435_lens) if args.d435_lens else "camera_info"},
    }
    out = calib / "d435_calib.json"
    if out.exists():
        history = calib / "history"
        history.mkdir(exist_ok=True)
        shutil.copy(out, history / f"d435_calib_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.write_text(json.dumps(result, indent=2))

    print(f"front_cam.yaml  {front_size[0]}x{front_size[1]}   "
          + (f"d435_cam.yaml  {d435_size[0]}x{d435_size[1]}" if d435_size else "D435 lens: camera_info"))
    print(f"base_link -> d435_optical: xyz {result['base_T_d435_xyz']} m, rpy {result['base_T_d435_rpy_deg']} deg")
    print(f"  vs the map's nominal D435: {moved * 1000:.0f} mm, {math.degrees(turned):.1f} deg apart")
    print(f"mount {chain.tip} -> d435_optical at waist {result['waist_joints']}: xyz {result['xyz']} m, rpy {result['rpy_deg']} deg")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
