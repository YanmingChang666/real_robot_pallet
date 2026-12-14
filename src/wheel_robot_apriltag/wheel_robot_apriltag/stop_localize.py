"""Measure where the chassis really stands at a stop, from the chassis camera
and (when present) the head D435.

The navigator stops within about 2 cm / 2 deg of a stop. Before the arm
moves, this node looks at the tags those cameras should see there (the
stand tag at the pickup, the pallet face tags at the parks, floor tags), and
solves the chassis pose from them with partial_tag.solve_cameras: a tag cut by
the image border is matched on its visible cells, using its known code, size
and map pose. The D435 adds floor tags when the chassis camera only sees a
strip of the stand tag.

    ros2 run wheel_robot_apriltag apriltag_stop_localize --ros-args \
        -p front_camera_yaml:=$PWD/calib/front_cam.yaml \
        -p d435_camera_yaml:=$PWD/calib/d435_cam.yaml \
        -p d435_calib:=$PWD/calib/d435_calib.json
    ros2 topic pub --once /apriltag/localize_stop std_msgs/msg/String "{data: pickup}"

Request: a stop name of the tile map, or ``x,y,yaw_deg``. Answer, one JSON
message on ``/apriltag/stop_pose``:

    {"stop": "pickup", "ok": true,
     "nominal": [x, y, yaw_deg],            the stop in the map
     "measured": [x, y, yaw_deg],           base_link in the world, median of the frames
     "offset": [ahead_m, left_m, yaw_deg],  measured - nominal, in the stop's frame
     "sigma": [x_m, y_m, yaw_deg], "spread_mm": ..., "frames": [used, taken],
     "tags": [{"id": 131, "visible": 0.62, "ncc": 0.97}], "why": ""}

The prior is the localizer's estimate (``/apriltag/odom``) when it is within
``prior_max_offset`` (0.10 m) of the stop, else the stop itself; the pose is
searched within ``search_xy`` / ``search_yaw_deg`` of it. Its yaw is used as a soft
prior (``yaw_sigma_deg``): one tag seen straight on pins distance and
sideways position sharply, but a turn about the tag barely changes the image.

Tags come from the map: ``tags`` (floor grid and pallet faces) and
``stop_tags`` (tags on fixed things, like the stand), in the map or in the
``stop_tags_file`` JSON (see config/stop_tags.example.json). An entry:

    {"id": 131, "size": 0.16, "quiet_zone": 0.02, "center": [0.5995, -1.6, 0.209],
     "right": [0, -1, 0], "up": [0, 0, 1], "note": "stand front face"}

``right`` is image right and ``up`` image up as the camera faces the tag.

At a park the chassis camera (about 0.21 m up, 0.20-0.24 m from the face)
sees only the lower 20-50 % of the pallet tag in front of it: the image
bottom cuts the tag and the layer-1 cartons overhanging the face hide its top
(``carton_occluder``). The partial match still pins the place point to a few
millimetres; see docs/apriltag_print/pallet_tags_placement_A4.pdf.
"""

import json
import math
import os
import threading

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String

from wheel_robot_apriltag.joint_buffer import JointBuffer
from wheel_robot_apriltag.localize import _gray
from wheel_robot_apriltag.partial_tag import CameraView, StopAligner, TagModel, solve_cameras
from wheel_robot_apriltag.tag_fusion import Detector, camera_in_base


def tag_models(world):
    """TagModels for every tag of the map: floor grid, pallet faces and ``stop_tags``."""
    entries = list(world.get("tags", [])) + list(world.get("stop_tags", []))
    seen, out = set(), []
    for entry in entries:
        if int(entry["id"]) in seen:
            continue
        seen.add(int(entry["id"]))
        out.append(TagModel.from_map(entry))
    return out


CARTON_HEIGHT = 0.10  # one carton layer


def occluders(world, cartons=True):
    """Boxes that hide tags from the chassis camera: the stand, the pallet (with its riser) and,
    with ``cartons``, the first carton layer.

    Layer-1 cartons overhang the pallet faces (``carton_bounds``: 130 mm on west/east, 70 mm on
    near/far) and hide the top of the pallet tags from the parks. Assuming them there even on an
    empty pallet only drops cells from the match; predicting cells visible that a carton hides
    would drag the match down (and get the stop refused). Higher layers are above the camera's
    line of sight to the face.
    """
    cell = world.get("cell", {})
    out = []
    if "stand_xy" in cell and "stand_size" in cell:
        (x, y), (sx, sy, sz) = cell["stand_xy"], cell["stand_size"]
        out.append(((x - sx / 2, y - sy / 2, 0.0), (x + sx / 2, y + sy / 2, sz)))
    if "pallet_origin" in cell and "pallet_footprint" in cell:
        (x0, y0), (lx, ly) = cell["pallet_origin"], cell["pallet_footprint"]
        top = float(cell.get("riser", {}).get("top_z", cell.get("pallet_height", 0.1)))
        out.append(((x0, y0, 0.0), (x0 + lx, y0 + ly, top)))
        if cartons and "carton_bounds" in cell:
            cx, cy, sx, sy = cell["carton_bounds"]
            out.append(((cx, cy, top), (cx + sx, cy + sy, top + CARTON_HEIGHT)))
    return out


def stop_pose(world, text):
    """(x, y, yaw) of a stop name or of ``x,y,yaw_deg``; None if unknown."""
    text = text.strip()
    for stop in world.get("cell", {}).get("stops", []):
        if stop["name"] == text:
            return (float(stop["x"]), float(stop["y"]), float(stop["yaw"]))
    parts = text.split(",")
    if len(parts) == 3:
        try:
            x, y, yaw = (float(p) for p in parts)
            return (x, y, math.radians(yaw))
        except ValueError:
            return None
    return None


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def fuse(results):
    """Median pose of the accepted frames and their spread (m)."""
    poses = np.array([r.pose for r in results if r.ok])
    if len(poses) == 0:
        return None, None
    yaw0 = poses[0, 2]
    yaws = np.array([yaw0 + _wrap(y - yaw0) for y in poses[:, 2]])
    pose = (float(np.median(poses[:, 0])), float(np.median(poses[:, 1])), float(_wrap(np.median(yaws))))
    spread = float(np.max(np.hypot(poses[:, 0] - pose[0], poses[:, 1] - pose[1])))
    return pose, spread


def offset_in_stop(nominal, measured):
    """measured - nominal: (ahead, left) in the stop's frame and the yaw difference."""
    c, s = math.cos(nominal[2]), math.sin(nominal[2])
    dx, dy = measured[0] - nominal[0], measured[1] - nominal[1]
    return (c * dx + s * dy, -s * dx + c * dy, _wrap(measured[2] - nominal[2]))


class StopLocalize(Node):
    def __init__(self):
        super().__init__("apriltag_stop_localize")
        self.declare_parameter("map_path", "wheel_robot_floor_tags_1x1.json")
        self.declare_parameter("camera", "front_cam")  # entry of the map's "cameras": the mount on base_link
        self.declare_parameter("image", "/driver/camera/front_cam/image/Data")
        self.declare_parameter("camera_info", "/driver/camera/front_cam/camera_info")
        self.declare_parameter("front_camera_yaml", "")  # lens file; else CameraInfo
        self.declare_parameter("frames", 3)
        self.declare_parameter("search_xy", 0.04)
        self.declare_parameter("search_yaw_deg", 4.0)
        self.declare_parameter("yaw_sigma_deg", 0.5)  # 0: no yaw prior
        self.declare_parameter("prior_topic", "/apriltag/odom")
        self.declare_parameter("prior_max_offset", 0.10)  # m: use the localizer's estimate as the prior within this of the stop
        self.declare_parameter("base_z", -1.0)  # base_link height above the floor (m); < 0: the map's base_z
        self.declare_parameter("stop_tags_file", "")  # JSON list of stop_tags (the measured stand tag), merged
        self.declare_parameter("still_speed", 0.01)  # m/s: frames while the chassis moves are skipped
        self.declare_parameter("carton_occluder", True)  # layer-1 cartons hide the top of the pallet tags
        self.declare_parameter("d435_image", "/camera/camera/color/image_raw")
        self.declare_parameter("d435_info", "/camera/camera/color/camera_info")
        self.declare_parameter("d435_camera_yaml", "")
        self.declare_parameter("d435_calib", "")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("joint_slack", 0.25)
        path = str(self.get_parameter("map_path").value)
        if not os.path.isabs(path) and not os.path.exists(path):
            from ament_index_python.packages import get_package_share_directory

            path = os.path.join(get_package_share_directory("wheel_robot_apriltag"), "config", os.path.basename(path))
        with open(path, encoding="utf-8") as handle:
            self.world = json.load(handle)
        extra = str(self.get_parameter("stop_tags_file").value).strip()
        if extra:
            with open(extra, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.world["stop_tags"] = list(self.world.get("stop_tags", [])) + list(loaded.get("stop_tags", loaded))
        self.tags = tag_models(self.world)
        camera = self.world["cameras"][str(self.get_parameter("camera").value)]
        self.base_T_camera = camera_in_base(camera)
        self.base_z = float(self.get_parameter("base_z").value)
        if self.base_z < 0:
            self.base_z = float(self.world.get("base_z", 0.0))
        self.K = self.D = None
        self.d435_K = self.d435_D = None
        from wheel_robot_apriltag.d435_calib_node import load_camera_yaml

        lens = str(self.get_parameter("front_camera_yaml").value).strip()
        if lens:
            self.K, self.D, _w, _h = load_camera_yaml(lens)
        d435_lens = str(self.get_parameter("d435_camera_yaml").value).strip()
        if d435_lens:
            self.d435_K, self.d435_D, _w, _h = load_camera_yaml(d435_lens)
        self.boxes = occluders(self.world, bool(self.get_parameter("carton_occluder").value))
        self.aligner = None
        self.d435_aligner = None
        self.mount = None
        self.chain = None
        self.joints = JointBuffer(seconds=3.0)
        calib = str(self.get_parameter("d435_calib").value).strip()
        if calib:
            from wheel_robot_apriltag.d435_calib import load_mount
            from wheel_robot_apriltag.urdf_chain import Chain

            self.mount, _info = load_mount(calib)
            self.chain = Chain()
        elif "d435" in self.world.get("cameras", {}):
            self.mount = camera_in_base(self.world["cameras"]["d435"])
        self.d435_image = str(self.get_parameter("d435_image").value).strip()
        self.d435_wanted = bool(self.d435_image) and self.d435_image.lower() not in ("none", "off", "-", "disabled")
        self.latest = {"front": None, "d435": None}  # (stamp_s, gray, detections)
        self._used_front = None
        self.detector = Detector()
        self.lock = threading.Lock()
        self.job = None  # {"stop", "nominal", "results", "taken"}
        self.odom = None
        self.pub = self.create_publisher(String, "/apriltag/stop_pose", 10)
        self.create_subscription(String, "/apriltag/localize_stop", self._on_request, 10)
        self.create_subscription(Image, str(self.get_parameter("image").value),
                                 lambda m: self._on_image("front", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, str(self.get_parameter("camera_info").value), self._on_info,
                                 qos_profile_sensor_data)
        reliable = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        if self.d435_wanted:
            self.create_subscription(Image, self.d435_image, lambda m: self._on_image("d435", m), reliable)
            info = str(self.get_parameter("d435_info").value).strip()
            if info and self.d435_K is None:
                self.create_subscription(CameraInfo, info, self._on_d435_info, reliable)
        if self.chain is not None:
            self.create_subscription(JointState, str(self.get_parameter("joint_states_topic").value), self._on_joints, 20)
        self.create_subscription(Odometry, str(self.get_parameter("prior_topic").value), self._on_odom, 10)
        stop_tags = [t["id"] for t in self.world.get("stop_tags", [])]
        d435_note = "d435 off"
        if self.d435_wanted:
            d435_note = f"d435 {self.d435_image}" + (" + mount" if self.chain is not None else " map pose")
        self.get_logger().info(
            f"{len(self.tags)} map tags ({'stop_tags ' + str(stop_tags) if stop_tags else 'no stop_tags'}); "
            f"front lens {'from ' + lens if lens else 'from CameraInfo'}; {d435_note}"
        )

    def _on_info(self, msg):
        if self.K is None and msg.k[0] > 0:
            self.K = np.array(msg.k, float).reshape(3, 3)
            self.D = np.array(msg.d, float) if len(msg.d) else None

    def _on_d435_info(self, msg):
        if self.d435_K is None and msg.k[0] > 0:
            self.d435_K = np.array(msg.k, float).reshape(3, 3)
            self.d435_D = np.array(msg.d, float) if len(msg.d) else None

    def _on_joints(self, msg):
        if self.chain is None:
            return
        values = {n: float(v) for n, v in zip(msg.name, msg.position) if n in self.chain.names}
        if not values:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t <= 0.0:
            now = self.get_clock().now().to_msg()
            t = now.sec + now.nanosec * 1e-9
        if not self.joints.items:
            values = {**{n: 0.0 for n in self.chain.names}, **values}
        self.joints.add(t, values)

    def _on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        speed = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw, speed)

    def _on_request(self, msg):
        nominal = stop_pose(self.world, msg.data)
        if nominal is None:
            self._answer({"stop": msg.data, "ok": False, "why": "unknown stop (name of the map, or x,y,yaw_deg)"})
            return
        with self.lock:
            self.job = {"stop": msg.data.strip(), "nominal": nominal, "results": [], "taken": 0}
            self.latest = {"front": None, "d435": None}
            self._used_front = None
        self.get_logger().info(f"localizing at '{msg.data.strip()}'")

    def _prior(self, nominal):
        # the localizer's estimate is the better centre for the search window whenever it
        # is plausibly at this stop (the navigator can stop a few cm past it)
        near = float(self.get_parameter("prior_max_offset").value)
        if self.odom is not None and math.hypot(self.odom[0] - nominal[0], self.odom[1] - nominal[1]) <= near:
            return self.odom[:3], True
        return nominal, False

    def _d435_T(self, stamp_s):
        if self.mount is None:
            return None
        if self.chain is None:
            return np.asarray(self.mount, float)
        slack = float(self.get_parameter("joint_slack").value)
        q = self.joints.at(stamp_s, slack=slack)
        if q is None:
            latest = self.joints.latest()
            if latest is None:
                return None
            q = latest[1]
        return self.chain.transform(q) @ self.mount

    def _on_image(self, name, msg):
        gray = _gray(msg)
        if gray is None:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.latest[name] = (stamp, gray, self.detector.detect(gray))
        self._maybe_solve()

    def _maybe_solve(self):
        with self.lock:
            job = self.job
        if job is None or self.K is None:
            return
        if self.odom is not None and self.odom[3] > float(self.get_parameter("still_speed").value):
            return
        front = self.latest.get("front")
        if front is None:
            return
        if self.d435_wanted and self.latest.get("d435") is None:
            return
        if front[0] == self._used_front:
            return
        height, width = front[1].shape[:2]
        if self.aligner is None or (self.aligner.width, self.aligner.height) != (width, height):
            self.aligner = StopAligner(
                self.K, self.D, (width, height), self.base_T_camera, self.tags, base_z=self.base_z, occluders=self.boxes
            )
        views = [CameraView(self.aligner, front[1], front[2], "front")]
        d435 = self.latest.get("d435")
        if d435 is not None and self.d435_K is not None:
            pose_T = self._d435_T(d435[0])
            if pose_T is not None:
                dh, dw = d435[1].shape[:2]
                if (self.d435_aligner is None or (self.d435_aligner.width, self.d435_aligner.height) != (dw, dh)):
                    self.d435_aligner = StopAligner(
                        self.d435_K, self.d435_D, (dw, dh), pose_T, self.tags, base_z=self.base_z, occluders=self.boxes
                    )
                else:
                    self.d435_aligner.base_T_camera = pose_T
                views.append(CameraView(self.d435_aligner, d435[1], d435[2], "d435"))
        prior, from_odom = self._prior(job["nominal"])
        sigma = float(self.get_parameter("yaw_sigma_deg").value)
        yaw_prior = (prior[2], math.radians(sigma)) if (from_odom and sigma > 0) else None
        search = (float(self.get_parameter("search_xy").value),) * 2 + (
            math.radians(float(self.get_parameter("search_yaw_deg").value)),
        )
        result = solve_cameras(views, prior, search=search, yaw_prior=yaw_prior)
        self._used_front = front[0]
        job["results"].append(result)
        job["taken"] += 1
        names = ",".join(v.name for v in views)
        self.get_logger().info(
            f"frame {job['taken']}: cameras [{names}] score {result.score:.2f} ok={result.ok} {result.why}"
        )
        if job["taken"] < int(self.get_parameter("frames").value):
            return
        with self.lock:
            self.job = None
        self._finish(job, yaw_prior is not None)

    def _finish(self, job, used_yaw_prior):
        nominal = job["nominal"]
        good = [r for r in job["results"] if r.ok]
        answer = {"stop": job["stop"], "nominal": [round(nominal[0], 4), round(nominal[1], 4), round(math.degrees(nominal[2]), 2)],
                  "frames": [len(good), job["taken"]], "yaw_prior": used_yaw_prior}
        pose, spread = fuse(job["results"])
        if pose is None:
            reasons = sorted({r.why for r in job["results"] if r.why})
            answer.update(ok=False, why="; ".join(reasons) or "no frame solved")
            self._answer(answer)
            return
        off = offset_in_stop(nominal, pose)
        last = good[-1]
        answer.update(
            ok=len(good) * 2 >= job["taken"] and spread < 0.01,
            measured=[round(pose[0], 4), round(pose[1], 4), round(math.degrees(pose[2]), 3)],
            offset=[round(off[0], 4), round(off[1], 4), round(math.degrees(off[2]), 3)],
            sigma=[round(last.sigma[0], 4), round(last.sigma[1], 4), round(math.degrees(last.sigma[2]), 3)],
            spread_mm=round(spread * 1000, 1),
            tags=[{"id": t.tag_id, "camera": t.camera, "visible": round(t.visible, 2), "ncc": round(t.ncc, 3)}
                  for t in last.tags],
            why="" if spread < 0.01 else f"frames disagree by {spread * 1000:.0f} mm",
        )
        if len(good) * 2 < job["taken"]:
            answer["why"] = f"only {len(good)} of {job['taken']} frames solved"
        self._answer(answer)

    def _answer(self, answer):
        text = json.dumps(answer)
        self.pub.publish(String(data=text))
        if answer.get("ok"):
            self.get_logger().info(text)
        else:
            self.get_logger().warning("not usable: " + text)


def main(args=None):
    rclpy.init(args=args)
    node = StopLocalize()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
