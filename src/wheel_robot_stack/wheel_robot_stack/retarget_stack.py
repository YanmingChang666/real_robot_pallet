"""Move simulation pick poses onto the chassis pose measured on the real robot.

Each StackingPose was taught with the chassis at the map stop (default
``pickup``: 0.054, -1.6, yaw 0). The suction cup's world pose is kept. The
torso (lift, waist pitch, waist yaw) stays as taught. The seven arm joints are
solved again so the cup lands on that same world point when ``base_link`` is
at the measured pose. The cup is also written in the real ``left_arm_base``.

    cd /home/nvidia/CYM/real_robot_pallet
    source install/setup.bash
    # follow /apriltag/odom; reprint when the chassis moves 5 mm or 0.3 deg
    ros2 run wheel_robot_stack retarget_stack
    ros2 run wheel_robot_stack retarget_stack --once
    ros2 run wheel_robot_stack retarget_stack --measured 0.0595,-1.6176,0.083

``--measured`` is base_link in the world (x, y, yaw_deg). ``--offset`` is
ahead, left, yaw_deg relative to the reference stop. With neither, the node
reads the live pose on ``/apriltag/odom`` and publishes the same text on
``/retarget_stack/poses``.
"""

import argparse
import math

import numpy as np

from wheel_robot_stack.arm_base import ArmBases, describe
from wheel_robot_stack.arm_remap import Remapper, from_offset, parse_pose
from wheel_robot_stack.chain import chassis_transform

# name, lift_m, waist_pitch_deg, waist_yaw_deg, J1..J7 deg. Taught in simulation.
POSES = (
    ("待机姿态", 0.020, 0.00, 0.0, (68.2, 59.9, -18.3, -134.0, 25.4, -34.3, -17.1)),
    ("拿料准备", 0.400, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("拿料预备", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("拿料靠近", 0.135, -22.9, 0.0, (-18.7, -89.9, 34.9, -53.1, 4.4, -34.8, -52.5)),
    ("拿料接触", 0.135, -22.9, 0.0, (-13.3, -92.8, 36.6, -46.0, 7.7, -36.1, -48.7)),
    ("拿料抬升", 0.135, -22.9, 0.0, (-17.6, -90.5, 35.2, -51.8, 5.1, -35.0, -51.7)),
    ("拿料提起", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("运输姿态", 0.400, -22.9, 0.00, (-42.4, -22.1, 125.0, -122.1, -133.4, -29.1, 5.3)),
    ("放置提起", 0.135, -22.9, 0.0, (-32.3, -84.5, 30.1, -64.6, -6.4, -35.0, -63.5)),
    ("放置准备", 0.020, -22.9, 0.00, (-28.7, -90.3, 50.7, -90.0, 90.1, -39.3, 5.9)),
    ("放置预备", 0.020, -22.9, 0.00, (-2.8, -99.2, 59.8, -58.7, 98.5, -30.5, 11.2)),
    ("放置回收", 0.020, -22.9, 0.00, (-28.7, -90.3, 50.7, -90.0, 90.1, -39.3, 5.9)),
    ("复位姿态", 0.020, 0.00, 0.0, (68.2, 59.9, -18.3, -134.0, 25.4, -34.3, -17.1)),
)

ARM = [f"Link{i}_L_joint" for i in range(1, 8)]
TORSO = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]


def joints_of(pose):
    """Taught joints in radians. Torso angles in the tuple are degrees; lift is metres."""
    _name, lift, pitch_deg, yaw_deg, arm_deg = pose
    values = {
        "linear_Link": float(lift),
        "waist_pitch_Link": math.radians(pitch_deg),
        "waist_yaw_Link": math.radians(yaw_deg),
    }
    values.update({name: math.radians(deg) for name, deg in zip(ARM, arm_deg)})
    return values


def _fmt(values):
    arm = ", ".join(f"{math.degrees(values[name]):.1f}" for name in ARM)
    return (
        f"{values['linear_Link']:.3f}, {math.degrees(values['waist_pitch_Link']):.2f}, "
        f"{math.degrees(values['waist_yaw_Link']):.2f}, ({arm})"
    )


def retarget(reference, measured, remapper=None, bases=None):
    """Yield one dict per pose: world cup, cup in the real arm base, new joints."""
    remapper = remapper or Remapper()
    bases = bases or ArmBases()
    rows = []
    for pose in POSES:
        name = pose[0]
        preset = joints_of(pose)
        cup = remapper.chain.fk(preset, chassis_transform(*reference))
        solved, problem = remapper.remap(preset, reference, measured)
        torso = {n: solved[n] for n in TORSO}
        arm_base = bases.pose("L", measured, torso)
        local = np.linalg.inv(arm_base) @ cup
        rows.append({
            "name": name,
            "ok": problem == "",
            "why": problem,
            "world": describe(cup),
            "in_arm_base": describe(local),
            "joints": solved,
            "preset": preset,
        })
    return rows


def render(measured, rows):
    """Text block: cup in the real left_arm_base, then the joints to command."""
    lines = [f"定位 ({measured[0]:.4f}, {measured[1]:.4f}, {math.degrees(measured[2]):.3f}°)"]
    for row in rows:
        cup = row["in_arm_base"]
        x, y, z = cup["xyz"]
        roll, pitch, yaw = cup["rpy_deg"]
        used = row["joints"] if row["ok"] else row["preset"]
        note = "" if row["ok"] else f"  # 保持示教关节：{row['why']}"
        lines.append(f"{row['name']}   xyz ({x:.4f}, {y:.4f}, {z:.4f})  rpy ({roll:.2f}, {pitch:.2f}, {yaw:.2f})")
        lines.append(f"  StackingPose(\"{row['name']}\", {_fmt(used)}),{note}")
        lines.append("")
    return "\n".join(lines)


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _moved(previous, measured, min_move_m, min_yaw_deg):
    if previous is None:
        return True
    if math.hypot(measured[0] - previous[0], measured[1] - previous[1]) >= min_move_m:
        return True
    turn = (measured[2] - previous[2] + math.pi) % (2.0 * math.pi) - math.pi
    return abs(turn) >= math.radians(min_yaw_deg)


def live(reference, once, min_move_m, min_yaw_deg, ros_args):
    """Recompute the poses whenever /apriltag/odom reports a new chassis pose."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    node = rclpy.create_node("retarget_stack")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(String, "/retarget_stack/poses", qos)
    remapper = Remapper()
    bases = ArmBases()
    state = {"pose": None, "done": False}

    def on_odom(msg):
        position = msg.pose.pose.position
        measured = (position.x, position.y, _yaw(msg.pose.pose.orientation))
        if not _moved(state["pose"], measured, min_move_m, min_yaw_deg):
            return
        state["pose"] = measured
        text = render(measured, retarget(reference, measured, remapper, bases))
        print(text, flush=True)
        pub.publish(String(data=text))
        if once:
            state["done"] = True
            rclpy.shutdown()

    node.create_subscription(Odometry, "/apriltag/odom", on_odom, 10)
    node.get_logger().info("等待 /apriltag/odom，底盘移动后重算 13 个码垛姿态")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if not state["done"]:
            rclpy.try_shutdown()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retarget simulation stacking poses onto the measured chassis.")
    parser.add_argument("--reference", default="0.054,-1.6,0", help="chassis x,y,yaw_deg where the poses were taught")
    parser.add_argument("--measured", default="", help="real base_link x,y,yaw_deg; omit to follow /apriltag/odom")
    parser.add_argument("--offset", default="", help="ahead,left,yaw_deg from /apriltag/stop_pose, added to --reference")
    parser.add_argument("--once", action="store_true", help="print one localization, then exit")
    parser.add_argument("--min-move", type=float, default=0.005, help="metres the chassis must move before a recompute")
    parser.add_argument("--min-yaw", type=float, default=0.3, help="degrees the chassis must turn before a recompute")
    args, ros_args = parser.parse_known_args(argv)
    reference = parse_pose(args.reference)
    if args.offset:
        ahead, left, yaw = (float(v) for v in args.offset.split(","))
        measured = from_offset(reference, (ahead, left, math.radians(yaw)))
    elif args.measured:
        measured = parse_pose(args.measured)
    else:
        return live(reference, args.once, args.min_move, args.min_yaw, ros_args)
    print(render(measured, retarget(reference, measured)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
