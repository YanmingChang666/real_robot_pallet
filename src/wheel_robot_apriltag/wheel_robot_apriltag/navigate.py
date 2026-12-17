"""Drive the palletizing stops from the AprilTag pose.

The chassis moves in straight world-X or world-Y lines and does not yaw on
the way. At the stop it rotates in place so +X faces the pallet. The pickup
stop faces the stand instead. Arms and suction are not commanded.
"""

import collections
import math
import signal
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState

from wheel_robot_nav.kinematics import MODULES, steer_error, twist_to_wheels
from wheel_robot_stack.pattern import (
    NoBasePose,
    _footprint_gap,
    _keep_out_rects,
    base_is_clear,
)

from wheel_robot_apriltag.motion import direction_gap, finish_step, holonomic_twist, wrap
from wheel_robot_apriltag.waypoints import tour, translate_leg


class AprilTagNavigate(Node):
    def __init__(self):
        super().__init__("apriltag_navigate")
        self.declare_parameter("max_boxes", 18)
        self.declare_parameter("execute", True)
        self.declare_parameter("route", "slots")
        self.declare_parameter("include_grid", True)
        self.declare_parameter("dwell", 1.0)
        self.declare_parameter("pos_tol", 0.03)
        self.declare_parameter("yaw_tol", 0.05)
        self.pose = None
        self.pose_time = None
        self.wheel_state = None
        self.steer_hold = [0.0, 0.0, 0.0, 0.0]
        # Staged navigation sets this so Nav2's swerve node stays the only
        # wheel publisher. Direct joint commands would fight /cmd_vel.
        # Real chassis: body twist on /move/ManualMoveCmd. The Linkhou controller
        # steers and drives; SetMotorCmd cannot spin the wheels while the steer
        # angles differ.
        self.declare_parameter("manual_move", False)
        self.declare_parameter("manual_max_linear", 0.15)
        self.declare_parameter("manual_max_yaw", 0.35)
        # Rotation applied to the body twist before ManualMoveCmd. 0: the Linkhou
        # chassis drives ManualMoveCmd in base_link as sent (nav_miss_2: teleop
        # vx/vy and tag-measured motion agree within a few mm/s). The 90 deg
        # error seen earlier was the odometry yaw, fixed in tile_localize; -90
        # here turned "drive forward" into "drive right".
        self.declare_parameter("cmd_axis_deg", 0.0)
        # Stop a leg when the chassis keeps moving this far (deg) off the
        # commanded direction for direction_check_s seconds. 0 disables.
        self.declare_parameter("direction_check_deg", 60.0)
        self.declare_parameter("direction_check_s", 1.5)
        self.pose_history = collections.deque(maxlen=200)
        # Two poses from the localizer: /apriltag/odom (jumps a few mm at each
        # tag fix) and /apriltag/odom_smooth (the same fusion, corrections fed
        # in at a bounded rate). use_smooth picks the one self.pose follows; a
        # subclass sets it per leg. Without odom_smooth the raw pose is used.
        self.use_smooth = False
        self.raw = None  # (pose, monotonic time)
        self.smooth = None
        # Set by a caller for a waypoint the route only passes through: return
        # as soon as it is reached, without stopping and settling there.
        self.pass_through = False
        self.manual_move = bool(self.get_parameter("manual_move").value)
        self.via_cmd_vel = self.manual_move
        self.cmd_pub = None
        if self.manual_move:
            self.cmd_pub = self.create_publisher(TwistStamped, "/move/ManualMoveCmd", 10)
            # Printed so a log shows which build is driving (nav_miss_3 still ran -90).
            self.get_logger().info(
                f"ManualMoveCmd: body twist rotated by cmd_axis_deg="
                f"{float(self.get_parameter('cmd_axis_deg').value):.1f} before sending"
            )
            self._prepare_manual_move()
            # Any other ManualMoveCmd publisher (cmd_vel_motor left running after
            # teleop streams zero twists at 20 Hz) cancels every command sent here.
            self._rival_noted = None
            self.create_timer(2.0, self._check_rival_publishers)
        self.steer_pub = self.create_publisher(JointState, "isaac_wheel_steer", 10)
        self.drive_pub = self.create_publisher(JointState, "isaac_wheel_drive", 10)
        self.path_pub = self.create_publisher(Path, "apriltag/path", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "apriltag/goal", 10)
        self.arrived_pub = self.create_publisher(PoseStamped, "apriltag/arrived", 10)
        self.create_subscription(Odometry, "apriltag/odom", self._on_odom, 10)
        self.create_subscription(Odometry, "apriltag/odom_smooth", self._on_smooth, 10)
        self.create_subscription(JointState, "isaac_joint_states", self._on_wheels, 10)

    def _on_odom(self, msg):
        self.raw = (_pose_of(msg), time.monotonic())
        if not self._smooth_selected():
            self._take_pose(self.raw[0])

    def _on_smooth(self, msg):
        self.smooth = (_pose_of(msg), time.monotonic())
        if self._smooth_selected():
            self._take_pose(self.smooth[0])

    def _smooth_selected(self):
        return self.use_smooth and self.smooth is not None and time.monotonic() - self.smooth[1] < 0.3

    def _take_pose(self, pose):
        self.pose = pose
        self.pose_time = self.get_clock().now()
        self.pose_history.append((time.monotonic(), pose))

    def select_pose(self, smooth):
        """Drive on the smooth pose (travel) or the raw one (fine positioning)."""
        if smooth == self.use_smooth:
            return
        self.use_smooth = smooth
        source = self.smooth if self._smooth_selected() else self.raw
        if source is not None:
            # Velocities from pose_history across the switch would see the gap.
            self.pose_history.clear()
            self._take_pose(source[0])

    def _measured_body_velocity(self, window=0.6):
        """Chassis velocity in base_link over the last ``window`` s of the pose, or None."""
        if len(self.pose_history) < 2:
            return None
        t1, p1 = self.pose_history[-1]
        for t0, p0 in reversed(self.pose_history):
            if t1 - t0 >= window:
                break
        else:
            return None
        dt = t1 - t0
        dx, dy = (p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt
        c, s = math.cos(p0[2]), math.sin(p0[2])
        return c * dx + s * dy, -s * dx + c * dy

    def _on_wheels(self, msg):
        self.wheel_state = msg

    def sleep(self, seconds):
        end = self.get_clock().now() + Duration(seconds=seconds)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self):
        try:
            stops = self._stops()
        except NoBasePose as error:
            self.get_logger().error(str(error))
            return
        self._log_stops(stops)
        self._publish_path(stops)
        if not bool(self.get_parameter("execute").value):
            self.get_logger().info("execute:=false, publishing the route only; the chassis stays still")
            self.sleep(0.3)
            self._publish_path(stops)
            return
        if not self._wait_pose(8.0):
            self.get_logger().error(
                "No /apriltag/odom within 8 s. Press Play on wheel_robot_floor_tags.usda and start apriltag_printed_localize."
            )
            return
        x, y, yaw = self.pose
        self.get_logger().info(f"Starting at ({x:.2f}, {y:.2f}) yaw {yaw:.2f}. Translate first, then yaw in place.")
        for stop in stops:
            if str(self.get_parameter("route").value) == "printed":
                where = stop.name
            else:
                where = "pickup" if stop.slot < 0 else f"layer {stop.layer + 1} slot {stop.slot}"
            self.get_logger().info(
                f"Driving to {where} ({stop.x:.2f}, {stop.y:.2f}), yaw {stop.yaw:.2f} after arrival"
            )
            self.goal_pub.publish(self._stamp((stop.x, stop.y, stop.yaw)))
            if not self._go(stop):
                self._stop_wheels()
                self.get_logger().error(f"Did not reach {where} ({stop.x:.3f}, {stop.y:.3f}) yaw {stop.yaw:.3f}")
                return
            self.arrived_pub.publish(self._stamp((stop.x, stop.y, stop.yaw)))
            base_x, base_y, base_yaw = self.pose
            self.get_logger().info(
                f"Arrived at {where}. Goal ({stop.x:.3f}, {stop.y:.3f}) yaw {stop.yaw:.3f},"
                f"measured ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f}"
            )
            self.sleep(float(self.get_parameter("dwell").value))
        self._stop_wheels()
        self.get_logger().info("All stops are done. Back at the pickup.")

    def _stops(self):
        route = str(self.get_parameter("route").value)
        limit = int(self.get_parameter("max_boxes").value)
        if route == "printed":
            from wheel_robot_apriltag.printed import printed_tour

            return printed_tour(
                include_grid=bool(self.get_parameter("include_grid").value),
                limit=max(0, limit),
            )
        count = limit if limit > 0 else 18
        return tour(count)

    def _log_stops(self, stops):
        self.get_logger().info(f"{len(stops)} stops. No yaw while translating; yaw only after stopping.")
        for stop in stops:
            kind = "facing the pickup" if stop.slot < 0 else "facing the pallet"
            self.get_logger().info(
                f"{stop.name} ({stop.x:.3f}, {stop.y:.3f}) yaw {stop.yaw:.3f}, {kind}"
            )

    def _publish_path(self, stops):
        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = self.get_clock().now().to_msg()
        cursor = self.pose if self.pose is not None else (stops[-1].x, stops[-1].y, stops[-1].yaw)
        path.poses.append(self._stamp(cursor))
        for stop in stops:
            try:
                points = translate_leg(cursor, stop)
            except NoBasePose:
                points = [(stop.x, stop.y, cursor[2])]
            for point in points:
                path.poses.append(self._stamp(point))
            path.poses.append(self._stamp((stop.x, stop.y, stop.yaw)))
            cursor = (stop.x, stop.y, stop.yaw)
        self.path_pub.publish(path)

    def _stamp(self, point):
        pose = PoseStamped()
        pose.header.frame_id = "world"
        pose.pose.position.x = float(point[0])
        pose.pose.position.y = float(point[1])
        pose.pose.orientation.z = math.sin(float(point[2]) / 2.0)
        pose.pose.orientation.w = math.cos(float(point[2]) / 2.0)
        return pose

    def _wait_pose(self, seconds):
        # Discovery takes wall time. The sim clock is several times realtime,
        # so an 8 s sim budget expired before /apriltag/odom was matched.
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            if self.pose is not None:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.pose is not None

    def _pose_fresh(self):
        if self.pose is None or self.pose_time is None:
            return False
        return (self.get_clock().now() - self.pose_time).nanoseconds < 0.5e9

    def _go(self, stop):
        if not self._translate(stop):
            return False
        return self._drive(stop.x, stop.y, stop.yaw, stop.yaw, turning=True)

    def _translate(self, stop):
        if self.pose is None:
            return False
        start = _relax(self.pose)
        try:
            points = translate_leg(start, stop)
        except NoBasePose:
            self.get_logger().info("Blocked at the current heading. Yaw to the pickup heading, then translate.")
            if abs(wrap(self.pose[2])) > 0.08 and not self._drive(
                self.pose[0], self.pose[1], 0.0, 0.0, turning=True
            ):
                return False
            start = _relax(self.pose)
            try:
                points = translate_leg(start, stop)
            except NoBasePose as error:
                self.get_logger().error(str(error))
                return False
        for point in points:
            if not self._drive(point[0], point[1], point[2], point[2], turning=False):
                return False
        return True

    def _drive(self, x, y, yaw, travel_yaw, turning):
        pos_tol = float(self.get_parameter("pos_tol").value)
        yaw_tol = float(self.get_parameter("yaw_tol").value)
        if not self._pose_fresh():
            self.sleep(0.2)
        if self.pose is None:
            self.get_logger().error("No AprilTag pose, cannot drive")
            return False
        distance = math.hypot(x - self.pose[0], y - self.pose[1])
        yaw_error = abs(wrap(yaw - self.pose[2]))
        # Sized from the real cruise speed: at 0.35 m/s a 3 m leg capped at
        # 0.15 m/s ran out of time mid-leg, stopped dead and restarted.
        cruise = max(0.05, self._cruise_speed())
        budget = min(120.0, max(15.0, distance / (0.7 * cruise) + yaw_error / 0.4 + 8.0))
        deadline = self.get_clock().now() + Duration(seconds=budget)
        settled = 0
        settle_yaw = None
        hold = list(self.steer_hold)
        still_pose = None
        still_since = None
        steer_pause = 0.0
        phase = "slide"
        last_report = self.get_clock().now()
        off_since = None
        check_deg = float(self.get_parameter("direction_check_deg").value)
        check_s = float(self.get_parameter("direction_check_s").value)
        goal = (float(x), float(y), float(yaw))
        reached = False
        while rclpy.ok() and self.get_clock().now() < deadline:
            if not self._pose_fresh():
                self._shape_reset()
                self._hold_still(hold)
                self.sleep(0.05)
                continue
            base_x, base_y, base_yaw = self.pose
            if turning:
                forward, lateral, turn, phase = finish_step(
                    self.pose, goal, phase, pos_tol=pos_tol, yaw_tol=yaw_tol
                )
                done = phase == "done"
            else:
                forward, lateral, turn, done = self._travel_twist(goal, travel_yaw, pos_tol, yaw_tol)
            forward, lateral, turn = self._keep_off_pallet(forward, lateral, turn)
            forward, lateral = self._shape(forward, lateral, turning, done)
            if not done and reached:
                # Hysteresis: once inside the tolerance, a tag fix that nudges the
                # estimate by a centimetre or a degree is not worth re-steering all
                # four modules for a tiny slide or yaw (seen as stop-and-twitch when
                # tags come and go). Only a clearly larger error resumes driving.
                gap_xy = math.hypot(goal[0] - base_x, goal[1] - base_y)
                gap_yaw = abs(wrap(goal[2] - base_yaw))
                if gap_xy <= 2.0 * pos_tol and (not turning or gap_yaw <= 2.0 * yaw_tol):
                    forward, lateral, turn, done = 0.0, 0.0, 0.0, True
            if done and self.pass_through and not turning:
                # A corner of the route: the next leg pulls any overshoot back
                # (cross-track gain), so keep rolling instead of stopping here.
                return True
            if done:
                reached = True
                self._shape_reset()
                if settled == 0:
                    settle_yaw = base_yaw
                settled += 1
                self._hold_still(hold)
                # Hold until the filtered yaw stops moving. A short settle
                # accepts the pose while the chassis is still coasting.
                yaw_settled = settle_yaw is not None and abs(wrap(base_yaw - settle_yaw)) <= 0.02
                if settled >= 6 and yaw_settled:
                    self._stop_wheels()
                    self.get_logger().info(
                        f"Chassis ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f}"
                    )
                    return True
                if settled >= 6:
                    settled = 0
                self.sleep(0.05)
                continue
            settled = 0
            settle_yaw = None
            if still_pose is None or math.hypot(base_x - still_pose[0], base_y - still_pose[1]) > 0.01 or abs(
                wrap(base_yaw - still_pose[2])
            ) > 0.02:
                still_pose = self.pose
                still_since = self.get_clock().now()
            elif (self.get_clock().now() - still_since).nanoseconds > 3.0e9:
                dist = math.hypot(goal[0] - base_x, goal[1] - base_y)
                yaw_gap = abs(wrap(goal[2] - base_yaw))
                if dist <= pos_tol and (not turning or yaw_gap <= yaw_tol):
                    self._stop_wheels()
                    self.get_logger().info(
                        f"Chassis at ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                        f"{dist * 100:.1f} cm from the goal"
                    )
                    return True
                still_since = self.get_clock().now()
                self.get_logger().warn("Chassis has not moved for 3 s; continuing with the current steer")
            measured = self._measured_steer()
            angles, drives = twist_to_wheels(forward, lateral, turn, hold)
            hold = angles
            self.steer_hold = angles
            aligned = measured is not None and all(
                steer_error(current, target) <= 0.20 for current, target in zip(measured, angles)
            )
            # Drive only after the steer joints have reached this maneuver.
            # Sending speed early yaws and translates at once, which walks the
            # chassis into the pallet and then freezes the final heading.
            if self.via_cmd_vel:
                self._send_twist(forward, lateral, turn)
                gap = direction_gap((forward, lateral), self._measured_body_velocity()) if check_deg > 0 else None
                if gap is None or abs(gap) <= math.radians(check_deg):
                    off_since = None
                elif off_since is None:
                    off_since = time.monotonic()
                elif time.monotonic() - off_since >= check_s:
                    self._stop_wheels()
                    axis = float(self.get_parameter("cmd_axis_deg").value)
                    self.get_logger().error(
                        f"Chassis moves {math.degrees(gap):+.0f} deg off the commanded direction "
                        f"for {check_s:.1f} s (cmd_axis_deg={axis:.1f}); stopping. If the chassis "
                        f"obeys ManualMoveCmd as sent, cmd_axis_deg should be about "
                        f"{math.degrees(wrap(math.radians(axis) - gap)):.0f}; otherwise check the "
                        "odometry yaw in tile_localize"
                    )
                    return False
            elif not aligned and steer_pause < 0.50:
                drives = [0.0, 0.0, 0.0, 0.0]
                steer_pause += 0.05
                deadline = deadline + Duration(seconds=0.05)
                self._send(angles, drives)
            else:
                if aligned:
                    steer_pause = 0.0
                self._send(angles, drives)
            now = self.get_clock().now()
            if (now - last_report).nanoseconds > 2.0e9:
                last_report = now
                dist = math.hypot(goal[0] - base_x, goal[1] - base_y)
                gap = "" if self.via_cmd_vel or aligned else ", steer not aligned yet"
                self.get_logger().info(
                    f"Chassis ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f}, {dist:.3f} m from the goal{gap}"
                )
            self.sleep(0.05)
        self._stop_wheels()
        if self.pose is None:
            self.get_logger().error(f"Did not reach ({x:.3f}, {y:.3f}); localization lost")
        else:
            base_x, base_y, base_yaw = self.pose
            self.get_logger().error(
                f"Did not reach ({x:.3f}, {y:.3f}); stopped at ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f}"
            )
        return False

    def _cruise_speed(self):
        """Travel speed the time budget of a leg is sized for."""
        if self.manual_move:
            return min(0.35, float(self.get_parameter("manual_max_linear").value))
        return 0.35

    def _travel_twist(self, goal, travel_yaw, pos_tol, yaw_tol):
        """``(forward, lateral, turn, done)`` on a leg that holds the heading."""
        return holonomic_twist(self.pose, goal, travel_yaw, False, pos_tol=pos_tol, yaw_tol=yaw_tol)

    def _shape(self, forward, lateral, turning, done):
        """Last change to the body command before it is sent. Unshaped here."""
        return forward, lateral

    def _shape_reset(self):
        """The chassis is being held still: forget any shaping state."""

    def _keep_off_pallet(self, forward, lateral, turn):
        """Drop any command that closes the gap to the pallet."""
        if self.pose is None:
            return forward, lateral, turn
        x, y, yaw = self.pose
        pallet, _stand = _keep_out_rects()
        gap = _footprint_gap((x, y, yaw), pallet)
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_x = cosine * forward - sine * lateral
        world_y = sine * forward + cosine * lateral
        center_x = pallet[0] + pallet[2] / 2.0
        center_y = pallet[1] + pallet[3] / 2.0
        inward_x = center_x - x
        inward_y = center_y - y
        norm = math.hypot(inward_x, inward_y) or 1.0
        closing = (world_x * inward_x + world_y * inward_y) / norm
        if gap < 0.16 and closing > 0.0:
            world_x -= closing * inward_x / norm
            world_y -= closing * inward_y / norm
            forward = cosine * world_x + sine * world_y
            lateral = -sine * world_x + cosine * world_y
            if gap < 0.12:
                turn = 0.0
        return forward, lateral, turn

    def _measured_steer(self):
        if self.wheel_state is None:
            return None
        positions = {}
        for name, value in zip(self.wheel_state.name, self.wheel_state.position):
            positions[name] = float(value)
            positions[name.rsplit("/", 1)[-1]] = float(value)
        angles = []
        for steer_name, _drive, _x, _y, _sign in MODULES:
            if steer_name not in positions:
                return None
            angles.append(positions[steer_name])
        return angles

    def _prepare_manual_move(self):
        from move.srv import SetControlMode, SetParkingMode

        mode = self.create_client(SetControlMode, "/move/SetControlMode")
        if not mode.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("move/SetControlMode is not available")
            return
        request = SetControlMode.Request()
        request.mode = 1
        future = mode.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if future.done() and future.result() is not None:
            result = future.result()
            self.get_logger().info(f"SetControlMode manual: {result.error_code} {result.error_msg}")
        parking = self.create_client(SetParkingMode, "/move/SetParkingMode")
        if not parking.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("move/SetParkingMode is not available")
            return
        request = SetParkingMode.Request()
        request.enable = False
        future = parking.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if future.done() and future.result() is not None:
            result = future.result()
            self.get_logger().info(f"SetParkingMode off: {result.error_code} {result.error_msg}")

    def _send_twist(self, forward, lateral, turn):
        if self.manual_move:
            cap = float(self.get_parameter("manual_max_linear").value)
            yaw_cap = float(self.get_parameter("manual_max_yaw").value)
            axis = math.radians(float(self.get_parameter("cmd_axis_deg").value))
            c, s = math.cos(axis), math.sin(axis)
            sent_x = c * float(forward) - s * float(lateral)
            sent_y = s * float(forward) + c * float(lateral)
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.twist.linear.x = max(-cap, min(cap, sent_x))
            msg.twist.linear.y = max(-cap, min(cap, sent_y))
            msg.twist.angular.z = max(-yaw_cap, min(yaw_cap, float(turn)))
            self.cmd_pub.publish(msg)
            return
        twist = Twist()
        twist.linear.x = float(forward)
        twist.linear.y = float(lateral)
        twist.angular.z = float(turn)
        self.cmd_pub.publish(twist)

    def _send(self, angles, drives):
        stamp = self.get_clock().now().to_msg()
        steer = JointState()
        steer.header.stamp = stamp
        steer.name = [module[0] for module in MODULES]
        steer.position = [float(value) for value in angles]
        drive = JointState()
        drive.header.stamp = stamp
        drive.name = [module[1] for module in MODULES]
        drive.velocity = [float(value) for value in drives]
        self.steer_pub.publish(steer)
        self.drive_pub.publish(drive)

    def _hold_still(self, hold):
        """Zero motion on the interface that drives the chassis."""
        if self.via_cmd_vel:
            self._send_twist(0.0, 0.0, 0.0)
        else:
            self._send(hold, [0.0, 0.0, 0.0, 0.0])

    def _check_rival_publishers(self):
        others = sorted(
            f"{info.node_namespace.rstrip('/')}/{info.node_name}"
            for info in self.get_publishers_info_by_topic("/move/ManualMoveCmd")
            if info.node_name != self.get_name()
        )
        if others and others != self._rival_noted:
            self.get_logger().error(
                f"other publisher(s) on /move/ManualMoveCmd: {', '.join(others)}. Their commands (cmd_vel_motor "
                "sends zero twists at 20 Hz while idle) cancel the navigator's and the chassis will not move. "
                "Stop them (Ctrl-C the teleop / cmd_vel_motor) before navigating."
            )
        elif not others and self._rival_noted:
            self.get_logger().info("no other /move/ManualMoveCmd publisher now")
        self._rival_noted = others

    def _stop_wheels(self):
        self._shape_reset()
        for _ in range(4):
            if self.via_cmd_vel:
                self._send_twist(0.0, 0.0, 0.0)
            else:
                self._send(self.steer_hold, [0.0, 0.0, 0.0, 0.0])
            self.sleep(0.05)


def _pose_of(msg):
    quat = msg.pose.pose.orientation
    yaw = math.atan2(2.0 * quat.w * quat.z, 1.0 - 2.0 * quat.z * quat.z)
    return (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)


def _relax(pose):
    """Nearest clear pose, so a few centimetres of tag noise can still plan."""
    if base_is_clear(pose):
        return pose
    for radius in (0.05, 0.10, 0.15):
        for index in range(16):
            angle = index * math.tau / 16.0
            trial = (pose[0] + radius * math.cos(angle), pose[1] + radius * math.sin(angle), pose[2])
            if base_is_clear(trial):
                return trial
    return pose


def init_keeping_context():
    """``rclpy.init`` for a node that must still publish a stop when it is told to quit.

    rclpy's own SIGINT/SIGTERM handlers shut the context down first, so the stop
    command sent on the way out failed with "publisher's context is invalid" and
    the chassis kept its last command. Here both signals raise KeyboardInterrupt
    instead and the context stays valid until main() has stopped the wheels.
    Installed explicitly: a background job started by a script inherits SIGINT
    as ignored, and Python leaves an ignored SIGINT alone.
    """
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def stop_and_shutdown(node):
    """Stop the wheels, then tear the node and the context down."""
    try:
        node._stop_wheels()
    except KeyboardInterrupt:  # a second signal while stopping: still tear down
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def main():
    init_keeping_context()
    node = AprilTagNavigate()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        stop_and_shutdown(node)
