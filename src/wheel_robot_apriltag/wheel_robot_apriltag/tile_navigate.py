"""Drive the chassis to named positions on the tile floor, on the tag + odometry pose.

Goals
* parameter ``goals``: ``;``-separated, run in order at start, e.g.
  ``"park_west_1;C5@90;pickup"``.
* topic ``apriltag/goto_name`` (``std_msgs/String``): same text, one goal, or
  JSON ``{"goal": "pickup", "id": "job-17"}`` to tag the goal with an id.
* topic ``apriltag/goto`` (``geometry_msgs/PoseStamped`` in ``world``).

Goals run one at a time in arrival order. ``apriltag/nav_cancel``
(``std_msgs/String``) cancels by id, goal text or name; empty, ``all`` or ``*``
cancels the running goal and the queue. The full scheduling interface is in
docs/navigation_interface.md.

A goal is a tile (``C2``: tile centre, heading kept; ``C2@90``: and heading
90 deg), a stacker stop (``pickup``, ``park_west_1`` ... see the map's
``cell.stops``), or ``x,y[,yaw_deg]`` in world metres.

Each goal: plan an axis-aligned route (``tile_map``), translate holding one
heading, stop at the start of the last leg until a fresh tag fix arrives (or
``checkpoint_wait`` runs out), drive the last leg, then yaw in place.
The drive loop itself is ``navigate.AprilTagNavigate._drive``.

``smooth_drive`` (default on): travel legs run on ``/apriltag/odom_smooth``
(tag corrections blended into wheel odometry, no jumps) with a continuous
braking profile to the next real stop, an acceleration limit, eased route
corners and no cross-track sign flips (each flip stops the Linkhou chassis to
re-steer); see ``smooth_drive``. The checkpoint then waits at the goal before
the fine positioning instead of stopping before the last leg. Only that fine
positioning and yaw at the goal run on the raw ``/apriltag/odom``.

Publishes ``apriltag/path``, ``apriltag/goal``, ``apriltag/arrived`` and JSON
``apriltag/nav_status`` lines: ``accepted``, ``started``, then one of
``arrived``/``failed``/``cancelled`` per goal (``planned`` in a dry run;
``rejected`` for a message that never queued a goal), and
``{"event": "done"}`` at the end of the ``goals`` list.

Paper on the floor (``avoid_sheets``, default on): routes keep the wheels off
the tag sheets where possible (see tile_map). ``apriltag/wheel_tracks`` draws
where the four wheels will roll (red: on paper), ``apriltag/trail`` the path
driven. While driving, wheel travel on paper is summed from the pose estimate
and reported per goal.

``execute:=false`` is a dry run: each goal is planned and drawn as if the
chassis had arrived at the previous one; the wheels never move.
"""

import json
import math
import time

import rclpy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.parameter import Parameter
from std_msgs.msg import String

from wheel_robot_apriltag.motion import wrap
from wheel_robot_apriltag.nav_queue import GoalCancelled, GoalQueue, parse_request
from wheel_robot_apriltag.navigate import AprilTagNavigate, init_keeping_context, stop_and_shutdown
from wheel_robot_apriltag.smooth_drive import CmdSmoother, TravelConfig, travel_twist
from wheel_robot_apriltag.tile_map import Goal, NoRoute, TileMap, footprint_gap


class TileNavigate(AprilTagNavigate):
    def __init__(self):
        super().__init__()
        self.declare_parameter("map_path", "")
        self.declare_parameter("goals", "")
        self.declare_parameter("serve", True)  # keep taking topic goals after the list
        self.declare_parameter("checkpoint_wait", 3.0)
        self.declare_parameter("fix_max_age", 0.6)
        self.declare_parameter("leg_pos_tol", 0.03)
        # Pull drift off a leg back while driving (see motion.CROSS_TRACK_GAIN); 0 = old behaviour.
        self.declare_parameter("cross_track_gain", 1.0)
        # Final arrival tolerances. Kept a touch wider than the tag-fix noise
        # (~4-8 mm xy, ~1 deg yaw per sample): too tight and a single noisy fix
        # near the goal re-triggers a slide/yaw correction, so the chassis hunts.
        # Override per run, e.g. real_run.sh ... -p final_pos_tol:=0.02.
        self.declare_parameter("final_pos_tol", 0.03)
        self.declare_parameter("final_yaw_tol", 0.05)
        # Between segments: turn in place only for a heading error above this
        # (rad). Route headings differ by 90 deg; a degree or two is a tag
        # correction, and the slide holds its world axis whatever the heading.
        self.declare_parameter("segment_yaw_tol", 0.08)
        # Position tolerance while turning in place between segments. Wheel scrub
        # and tag corrections move the estimate a few cm during the turn; the next
        # leg drives to an absolute point anyway, so do not slide back for it.
        self.declare_parameter("turn_pos_tol", 0.08)
        # Checkpoint: skip the stop while the localizer's own one-sigma is within
        # these, and stop waiting once neither camera has seen any tag for
        # checkpoint_blind_s (waiting at a spot with no tag in view cannot help).
        self.declare_parameter("checkpoint_sigma_cm", 1.5)
        self.declare_parameter("checkpoint_sigma_deg", 1.0)
        self.declare_parameter("checkpoint_blind_s", 1.0)
        self.declare_parameter("margin", 0.08)
        self.declare_parameter("avoid_sheets", True)
        self.declare_parameter("wheel_contact", 0.05)
        self.declare_parameter("sheet_margin", 0.03)
        # Dry run without localization: plan from this goal (e.g. "pickup") instead of the estimate.
        self.declare_parameter("dry_start", "")
        # Smooth travel (smooth_drive.py). travel_speed 0: manual_max_linear on
        # the real chassis, 0.30 m/s in simulation.
        self.declare_parameter("smooth_drive", True)
        self.declare_parameter("travel_speed", 0.0)
        self.declare_parameter("travel_accel", 0.20)  # m/s^2 speeding up
        self.declare_parameter("travel_decel", 0.15)  # m/s^2 the braking profile plans with
        self.declare_parameter("cmd_decel", 0.30)  # m/s^2 limit on the command slowing down
        self.declare_parameter("brake_lag", 0.25)  # s before the chassis follows a command
        self.declare_parameter("min_speed", 0.02)
        self.declare_parameter("corner_speed", 0.08)
        self.declare_parameter("corner_cross_tol", 0.05)
        self.declare_parameter("cross_track_max", 0.03)  # m/s
        self.declare_parameter("axis_flip_speed", 0.02)  # m/s; smaller reversals of one axis are held at 0
        path = str(self.get_parameter("map_path").value) or None
        self.map = TileMap(path)
        self.map.avoid_sheets = bool(self.get_parameter("avoid_sheets").value)
        from wheel_robot_apriltag import motion

        motion.CROSS_TRACK_GAIN = float(self.get_parameter("cross_track_gain").value)
        self.map.wheel_contact = float(self.get_parameter("wheel_contact").value)
        self.map.sheet_margin = float(self.get_parameter("sheet_margin").value)
        self.tracks_pub = self.create_publisher(MarkerArray, "apriltag/wheel_tracks", 10)
        self.trail_pub = self.create_publisher(Path, "apriltag/trail", 10)
        self.trail = Path()
        self.trail.header.frame_id = "world"
        self.paper = {}  # sheet id -> wheel metres on it, while driving the current goal
        self.last_monitor = None
        self.queue = GoalQueue()
        self.listed_left = 0  # goals from the ``goals`` parameter not finished yet
        self.last_fix = None  # monotonic time of the last accepted tag fix
        self.sigma = None  # (xy m, yaw rad) one-sigma from /apriltag/odom
        self.last_frame = None  # monotonic time of the last processed camera frame
        self.last_seen = None  # ... of the last frame with any tag detected
        self.guard = 0.05
        self.smooth_drive = bool(self.get_parameter("smooth_drive").value)
        speed = float(self.get_parameter("travel_speed").value)
        if speed <= 0.0:
            speed = float(self.get_parameter("manual_max_linear").value) if self.manual_move else 0.30
        self.travel = TravelConfig(
            v_max=speed,
            v_min=float(self.get_parameter("min_speed").value),
            decel=float(self.get_parameter("travel_decel").value),
            lag=float(self.get_parameter("brake_lag").value),
            corner_speed=min(speed, float(self.get_parameter("corner_speed").value)),
            corner_cross_tol=float(self.get_parameter("corner_cross_tol").value),
            cross_gain=float(self.get_parameter("cross_track_gain").value),
            cross_max=float(self.get_parameter("cross_track_max").value),
        )
        self.smoother = CmdSmoother(
            accel=float(self.get_parameter("travel_accel").value),
            decel=float(self.get_parameter("cmd_decel").value),
            flip_speed=float(self.get_parameter("axis_flip_speed").value),
        )
        self.stop_after = 0.0  # route metres past the current point before the next stop
        self.leg_axis = None  # unit world vector of the current travel leg
        self.leg_goal = None
        self.next_point = None  # the point after a pass-through corner
        if self.smooth_drive:
            self.get_logger().info(
                f"smooth_drive: cruise {speed:.2f} m/s, accel {self.smoother.accel:.2f} m/s^2, "
                f"corners {self.travel.corner_speed:.2f} m/s; travel on /apriltag/odom_smooth"
            )
        self.status_pub = self.create_publisher(String, "apriltag/nav_status", 10)
        self.create_subscription(PoseWithCovarianceStamped, "apriltag/tag_fix", self._on_fix, 10)
        self.create_subscription(String, "apriltag/status", self._on_status, 20)
        self.create_subscription(String, "apriltag/goto_name", self._on_goal_name, 10)
        self.create_subscription(PoseStamped, "apriltag/goto", self._on_goal_pose, 10)
        self.create_subscription(String, "apriltag/nav_cancel", self._on_cancel, 10)

    # -- inputs --------------------------------------------------------------

    def _on_fix(self, _msg):
        self.last_fix = time.monotonic()

    def _on_status(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        if "camera" not in data or data.get("skipped"):
            return
        now = time.monotonic()
        self.last_frame = now
        if data.get("seen"):
            self.last_seen = now

    def _on_odom(self, msg):
        super()._on_odom(msg)
        cov = msg.pose.covariance
        self.sigma = (math.sqrt(max(cov[0], cov[7], 0.0)), math.sqrt(max(cov[35], 0.0)))
        pose = self.pose
        if self.last_monitor is not None:
            moved = self.map.wheel_points(pose) - self.map.wheel_points(self.last_monitor)
            per_wheel = (moved ** 2).sum(axis=1) ** 0.5
            if float(per_wheel.max()) < 0.002:
                return
            for wheel, sheet in self.map.wheels_on_sheets(pose):
                self.paper[sheet] = self.paper.get(sheet, 0.0) + float(per_wheel[wheel])
        self.last_monitor = pose
        last = self.trail.poses[-1].pose.position if self.trail.poses else None
        if last is None or math.hypot(pose[0] - last.x, pose[1] - last.y) > 0.03:
            self.trail.poses.append(self._stamp(pose))
            if len(self.trail.poses) > 5000:
                self.trail.poses = self.trail.poses[-5000:]
            self.trail.header.stamp = self.get_clock().now().to_msg()
            self.trail_pub.publish(self.trail)

    def _on_goal_name(self, msg):
        text, goal_id = msg.data, None
        try:
            text, goal_id = parse_request(msg.data)
            goal = self.map.parse_goal(text)
        except ValueError as error:
            self.get_logger().error(str(error))
            # Answer the sender too, so a typo is not mistaken for a goal still queued.
            self._report({"event": "rejected", "goal": text.strip(), "request": text, "id": goal_id, "reason": str(error)})
            return
        if goal_id is not None and goal_id in self.queue.active_ids():
            # The goal with this id is still on its way: this message is the
            # duplicate, so its answer must not read as that goal's result.
            self.get_logger().warn(f"id {goal_id!r} is already queued or running; ignoring the repeat")
            self._report({"event": "rejected", "goal": goal.name, "request": text, "id": goal_id, "duplicate": True,
                          "reason": f"id {goal_id!r} is already queued or running"})
            return
        goal.request = text
        goal.id = goal_id
        self._accept(goal)

    def _on_goal_pose(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.position
        self._accept(Goal(f"pose ({p.x:.2f}, {p.y:.2f})", p.x, p.y, yaw))

    def _accept(self, goal):
        ahead = self.queue.ahead()
        self.queue.push(goal)
        self._goal_event("accepted", goal, ahead=ahead)

    def _on_cancel(self, msg):
        target = msg.data.strip()
        removed, running = self.queue.cancel(target)
        for goal in removed:
            self.get_logger().warn(f"Goal {goal.name} cancelled before it started")
            self._goal_event("cancelled", goal, was="queued")
            if goal.listed:
                self._listed_finished()
        if running is not None:
            self.get_logger().warn(f"Cancelling goal {running.name}: stopping the wheels")
        if not removed and running is None:
            self._report({"event": "cancel_unmatched", "target": target})

    def _check_cancel(self):
        if self.queue.cancel_current:
            raise GoalCancelled()

    def sleep(self, seconds):
        # Every wait in the drive loop passes through here, so a cancel of the
        # running goal takes effect within one control tick.
        super().sleep(seconds)
        self._check_cancel()

    def _listed_finished(self):
        self.listed_left -= 1
        if self.listed_left == 0:
            self._report({"event": "done"})

    # -- main ----------------------------------------------------------------

    def run(self):
        for text in str(self.get_parameter("goals").value).split(";"):
            if text.strip():
                try:
                    goal = self.map.parse_goal(text)
                except ValueError as error:
                    self.get_logger().error(str(error))
                    return
                goal.request, goal.listed = text.strip(), True
                self.queue.push(goal)
        listed = len(self.queue)
        self.listed_left = listed
        dry_start = str(self.get_parameter("dry_start").value).strip()
        if not bool(self.get_parameter("execute").value) and dry_start:
            start = self.map.parse_goal(dry_start)
            self.dry_pose = (start.x, start.y, start.yaw if start.yaw is not None else 0.0)
            self.get_logger().info(f"Dry run from {start.name}: planning and drawing only, the wheels stay still.")
            for _ in range(10):  # let RViz subscribers connect
                rclpy.spin_once(self, timeout_sec=0.1)
        elif not self._wait_pose(30.0):
            self.get_logger().error(
                "No /apriltag/odom within 30 s: is Isaac Sim playing, and are wheel_odometry and "
                "apriltag_tile_localize running? The localizer starts publishing after its first tag fix."
            )
            return
        x, y, yaw = self.pose if self.pose is not None else self.dry_pose
        self.get_logger().info(
            f"Localized at ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg, tile {self.map.tile_name(x, y)}. "
            f"{listed} goal(s) queued."
        )
        while rclpy.ok():
            if self.queue:
                goal = self.queue.pop()
                self._goal_event("started", goal)
                try:
                    self.go_to(goal, start=getattr(self, "dry_pose", None))
                except GoalCancelled:
                    # Clear the flag first: stopping the wheels sleeps, and must not raise again.
                    self.queue.finish()
                    self._stop_wheels()
                    self.get_logger().warn(f"Goal {goal.name} cancelled; wheels stopped")
                    estimate = list(self.pose) if self.pose is not None else None
                    self._goal_event("cancelled", goal, was="running", estimate=estimate)
                finally:
                    self.queue.finish()
                if goal.listed:
                    self._listed_finished()
                continue
            if not bool(self.get_parameter("serve").value):
                break
            rclpy.spin_once(self, timeout_sec=0.1)

    def go_to(self, goal, start=None):
        dry = not bool(self.get_parameter("execute").value)
        if not dry:
            # Plan from a tag-checked pose: a start that is only odometry carries
            # whatever drift built up since the last fix into every leg.
            self._checkpoint("the route is planned from odometry since the previous fix")
        start = start or self.pose
        self.goal_pub.publish(self._stamp((goal.x, goal.y, goal.yaw if goal.yaw is not None else start[2])))
        try:
            plan = self.map.plan(start, goal, margin=float(self.get_parameter("margin").value))
        except NoRoute as error:
            self.get_logger().error(str(error))
            self._goal_event("failed", goal, reason=str(error))
            return False
        self._publish_plan(start, plan)
        self._publish_tracks(start, plan)
        text = " | ".join(
            f"heading {math.degrees(yaw):.0f} deg: " + " -> ".join(f"({px:.2f}, {py:.2f})" for px, py in points)
            for yaw, points in plan.segments
        )
        exposure = plan.exposure or self.map.exposure(start, plan)
        on_paper = exposure["metres"] + exposure["turn_metres"]
        self.get_logger().info(
            f"Goal {goal.name}: {text}, then yaw to {math.degrees(plan.goal_yaw):.0f} deg. "
            + (f"Wheels on paper: {on_paper:.2f} m planned (sheets {exposure['sheets']})" if on_paper > 0 else "Wheels stay off the paper.")
        )
        if dry:
            end = (plan.segments[-1][1][-1][0], plan.segments[-1][1][-1][1], plan.goal_yaw)
            self._goal_event("planned", goal, goal_pose=list(end), paper_m_planned=round(on_paper, 3), sheets=exposure["sheets"])
            self.dry_pose = end
            self.queue.finish()  # a cancel during the dwell no longer applies to this goal
            self.sleep(float(self.get_parameter("dwell").value))
            return True
        self.paper = {}
        # Inward motion is only refused closer than the goal itself sits to the cartons.
        goal_gap = footprint_gap((goal.x, goal.y, plan.goal_yaw), self.map.half, self.map.obstacles["cartons"])
        self.guard = max(0.0, min(0.05, goal_gap - 0.02))
        ok = True
        last_segment = len(plan.segments) - 1
        for index, (yaw, points) in enumerate(plan.segments):
            if ok and abs(wrap(yaw - self.pose[2])) > float(self.get_parameter("segment_yaw_tol").value):
                ok = self._leg(self.pose[0], self.pose[1], yaw, turning=True, final=False)
            for k, (px, py) in enumerate(points):
                if not ok:
                    break
                final = index == last_segment and k == len(points) - 1
                if final and not self.smooth_drive:
                    self._checkpoint("the last leg runs on odometry since the previous fix")
                # Roll through a corner only when the next point keeps this heading;
                # before a turn in place, stop first.
                corner = k < len(points) - 1
                # Brake for the next real stop, not for every corner on the way.
                self.stop_after = sum(
                    math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points[k:], points[k + 1:])
                )
                self.next_point = points[k + 1] if corner else None
                ok = self._leg(px, py, yaw, turning=False, final=final, pass_through=corner)
        if ok:
            gx, gy = plan.segments[-1][1][-1]
            if self.smooth_drive:
                # Stopped at the goal anyway: wait for a fresh fix here, then
                # position finely on the raw pose.
                self.select_pose(False)
                self._checkpoint("the fine positioning runs on odometry since the previous fix")
            ok = self._leg(gx, gy, plan.goal_yaw, turning=True, final=True)
        self._stop_wheels()
        if not ok:
            self._goal_event("failed", goal, reason="drive loop gave up")
            return False
        x, y, yaw = self.pose
        self.arrived_pub.publish(self._stamp(self.pose))
        error_cm = math.hypot(goal.x - x, goal.y - y) * 100.0
        self.get_logger().info(
            f"Arrived at {goal.name}: estimate ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg, "
            f"{error_cm:.1f} cm from the goal by the estimate"
        )
        driven = sum(self.paper.values())
        if driven > 0:
            self.get_logger().warn(
                f"Wheels rolled about {driven:.2f} m on paper getting here (by the estimate): "
                + ", ".join(f"sheet {k} {v:.2f} m" for k, v in sorted(self.paper.items()))
            )
        self._goal_event(
            "arrived",
            goal,
            goal_pose=[goal.x, goal.y, plan.goal_yaw],
            estimate=[x, y, yaw],
            paper_m_planned=round(on_paper, 3),
            paper_m_estimated=round(driven, 3),
            sheets=sorted(self.paper),
        )
        self.queue.finish()  # a cancel during the dwell no longer applies to this goal
        self.sleep(float(self.get_parameter("dwell").value))
        return True

    def _leg(self, x, y, yaw, turning, final, pass_through=False):
        tol = float(self.get_parameter("final_pos_tol" if final else "leg_pos_tol").value)
        if turning and not final:
            tol = max(tol, float(self.get_parameter("turn_pos_tol").value))
        self.pass_through = pass_through and not final and not turning
        # Travel on the smooth pose; fine positioning at the goal on the raw one.
        self.select_pose(self.smooth_drive and not (turning and final))
        self.leg_axis = None
        params = [Parameter("pos_tol", Parameter.Type.DOUBLE, tol)]
        if final:
            params.append(Parameter("yaw_tol", Parameter.Type.DOUBLE, float(self.get_parameter("final_yaw_tol").value)))
        self.set_parameters(params)
        # _drive's time budget is wall time sized for real-time motion. When the
        # simulator runs slower than real time (or the last centimetres are slow)
        # it gives up while the chassis is still closing in. Continue while each
        # attempt makes progress; stop when one does not.
        remaining = self._remaining(x, y, yaw, turning)
        for attempt in range(5):
            if self._drive(x, y, yaw, yaw, turning=turning):
                return True
            now = self._remaining(x, y, yaw, turning)
            if now > remaining - 0.005:
                self.get_logger().error(f"No progress toward ({x:.3f}, {y:.3f}); giving up this leg")
                return False
            self.get_logger().info(f"Leg budget ran out still closing in ({now * 100:.1f} cm/rad-equivalent left); continuing")
            remaining = now
        return False

    # -- smooth travel (smooth_drive.py) -------------------------------------

    def _cruise_speed(self):
        if self.smooth_drive:
            return self.travel.v_max
        return super()._cruise_speed()

    def _travel_twist(self, goal, travel_yaw, pos_tol, yaw_tol):
        if not self.smooth_drive:
            return super()._travel_twist(goal, travel_yaw, pos_tol, yaw_tol)
        ex, ey = goal[0] - self.pose[0], goal[1] - self.pose[1]
        if self.leg_axis is None or self.leg_goal != goal[:2]:
            # Route legs run along one world axis: fix it at the start of the leg
            # so a few mm of error near the end cannot swap the axes.
            self.leg_goal = goal[:2]
            self.leg_axis = (math.copysign(1.0, ex), 0.0) if abs(ex) >= abs(ey) else (0.0, math.copysign(1.0, ey))
            if self.pass_through and self.next_point is not None:
                self.smoother.prefer(_body_signs(self.pose[2], goal, self.next_point))
        corner = self.pass_through
        forward, lateral, done = travel_twist(
            self.pose, goal, self.leg_axis, self.stop_after if corner else 0.0, corner, self.travel, pos_tol
        )
        return forward, lateral, 0.0, done

    def _shape(self, forward, lateral, turning, done):
        if not self.smooth_drive or turning:
            return forward, lateral
        if done:
            return 0.0, 0.0
        return self.smoother.step(forward, lateral, self.get_clock().now().nanoseconds * 1e-9)

    def _shape_reset(self):
        self.smoother.reset()

    def _remaining(self, x, y, yaw, turning):
        """Distance left, plus the heading error (0.3 m per rad) when the leg turns."""
        if self.pose is None:
            return float("inf")
        left = math.hypot(x - self.pose[0], y - self.pose[1])
        if turning:
            left += 0.3 * abs(wrap(yaw - self.pose[2]))
        return left

    def _checkpoint(self, without="the last leg runs on odometry since the previous fix"):
        """Hold still until a tag fix newer than the stop arrives, or ``checkpoint_wait`` passes."""
        max_age = float(self.get_parameter("fix_max_age").value)
        if self.last_fix is not None and time.monotonic() - self.last_fix <= max_age:
            return
        # No recent fix, but the localizer still trusts its estimate: stopping
        # here only makes the motion stutter where tags are sparse.
        sigma_xy_max = float(self.get_parameter("checkpoint_sigma_cm").value) / 100.0
        sigma_yaw_max = math.radians(float(self.get_parameter("checkpoint_sigma_deg").value))
        if self.sigma is not None and self.sigma[0] <= sigma_xy_max and self.sigma[1] <= sigma_yaw_max:
            self.get_logger().info(
                f"Checkpoint: no fresh fix, but the estimate is within {self.sigma[0] * 100:.1f} cm / "
                f"{math.degrees(self.sigma[1]):.1f} deg; not stopping"
            )
            return
        self._stop_wheels()
        stopped = time.monotonic()
        deadline = stopped + float(self.get_parameter("checkpoint_wait").value)
        blind_s = float(self.get_parameter("checkpoint_blind_s").value)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            self._check_cancel()
            now = time.monotonic()
            if self.last_fix is not None and self.last_fix >= stopped:
                self.get_logger().info(f"Checkpoint: fresh tag fix after {now - stopped:.1f} s")
                return
            frames_since = self.last_frame is not None and self.last_frame >= stopped
            seen_since = self.last_seen is not None and self.last_seen >= stopped
            if now - stopped >= blind_s and frames_since and not seen_since:
                self.get_logger().warn(
                    f"Checkpoint: no tag in view of either camera for {now - stopped:.1f} s; {without}"
                )
                return
        self.get_logger().warn(
            f"Checkpoint: no tag fix in {float(self.get_parameter('checkpoint_wait').value):.1f} s; {without}"
        )

    def _publish_tracks(self, start, plan):
        """Where the four wheels will roll: grey lines, red where on paper."""
        array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        array.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        poses = [start]
        for yaw, points in plan.segments:
            poses += _turn(poses[-1], yaw) + [(px, py, yaw) for px, py in points]
        poses += _turn(poses[-1], plan.goal_yaw)
        dense = []
        for a, b in zip(poses, poses[1:]):
            n = max(1, int(max(math.hypot(b[0] - a[0], b[1] - a[1]), abs(wrap(b[2] - a[2])) * 0.32) / 0.02))
            dense += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, a[2] + wrap(b[2] - a[2]) * i / n) for i in range(n)]
        dense.append(poses[-1])
        wheels = [self.map.wheel_points(p) for p in dense]
        for w in range(len(self.map.wheel_offsets)):
            line = Marker()
            line.header.frame_id = "world"
            line.header.stamp = stamp
            line.ns, line.id, line.type, line.action = "wheel_paths", w, Marker.LINE_STRIP, Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.012
            line.color.r, line.color.g, line.color.b, line.color.a = 0.7, 0.7, 0.7, 0.8
            line.points = [Point(x=float(pts[w, 0]), y=float(pts[w, 1]), z=0.004) for pts in wheels]
            array.markers.append(line)
        exposure = plan.exposure or self.map.exposure(start, plan)
        hot = Marker()
        hot.header.frame_id = "world"
        hot.header.stamp = stamp
        hot.ns, hot.id, hot.type, hot.action = "on_paper", 0, Marker.LINE_LIST, Marker.ADD
        hot.pose.orientation.w = 1.0
        hot.scale.x = 0.03
        hot.color.r, hot.color.g, hot.color.b, hot.color.a = 1.0, 0.1, 0.1, 0.95
        for a, b, _sheet in exposure["tracks"]:
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.005:
                b = (a[0] + 0.01, a[1])
            hot.points += [Point(x=a[0], y=a[1], z=0.006), Point(x=b[0], y=b[1], z=0.006)]
        if hot.points:
            array.markers.append(hot)
        self.tracks_pub.publish(array)

    def _report(self, data):
        self.status_pub.publish(String(data=json.dumps(data)))

    def _goal_event(self, event, goal, **extra):
        """One nav_status line about ``goal``: event, goal, request, id, then ``extra``."""
        self._report({"event": event, "goal": goal.name, "request": goal.request, "id": goal.id, **extra})

    def _publish_plan(self, start, plan):
        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses.append(self._stamp(start))
        for yaw, points in plan.segments:
            for px, py in points:
                path.poses.append(self._stamp((px, py, yaw)))
        gx, gy = plan.segments[-1][1][-1]
        path.poses.append(self._stamp((gx, gy, plan.goal_yaw)))
        self.path_pub.publish(path)

    def _keep_off_pallet(self, forward, lateral, turn):
        """Drop any command that closes the gap to the cartons once inside the goal's own gap."""
        if self.pose is None:
            return forward, lateral, turn
        x, y, yaw = self.pose
        rect = self.map.obstacles["cartons"]
        gap = footprint_gap(self.pose, self.map.half, rect)
        if gap >= self.guard:
            return forward, lateral, turn
        cosine, sine = math.cos(yaw), math.sin(yaw)
        world_x = cosine * forward - sine * lateral
        world_y = sine * forward + cosine * lateral
        inward_x = (rect[0] + rect[2]) / 2.0 - x
        inward_y = (rect[1] + rect[3]) / 2.0 - y
        norm = math.hypot(inward_x, inward_y) or 1.0
        closing = (world_x * inward_x + world_y * inward_y) / norm
        if closing > 0.0:
            world_x -= closing * inward_x / norm
            world_y -= closing * inward_y / norm
            forward = cosine * world_x + sine * world_y
            lateral = -sine * world_x + cosine * world_y
            turn = 0.0
        return forward, lateral, turn


def _body_signs(yaw, a, b):
    """Signs of the base_link (forward, lateral) components of the direction a -> b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (0, 0)
    c, s = math.cos(yaw), math.sin(yaw)
    body = ((c * dx + s * dy) / norm, (-s * dx + c * dy) / norm)
    return tuple(0 if abs(v) < 0.5 else (1 if v > 0 else -1) for v in body)


def _turn(pose, yaw):
    """Intermediate poses of a yaw in place (for drawing the wheel arcs)."""
    delta = wrap(yaw - pose[2])
    if abs(delta) < 1e-3:
        return []
    n = max(2, int(abs(delta) / math.radians(5)))
    return [(pose[0], pose[1], pose[2] + delta * i / n) for i in range(1, n + 1)]


def main():
    init_keeping_context()
    node = TileNavigate()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.queue.finish()  # a pending cancel must not interrupt the final stop
        stop_and_shutdown(node)


if __name__ == "__main__":
    main()
