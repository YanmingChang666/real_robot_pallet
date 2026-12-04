"""Collision-checked torso/arm placement with a measured, level release fallback."""
import copy
import math
import time

import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import GetPositionIK
from shape_msgs.msg import SolidPrimitive
from .handling import pose_angles, world_down_quaternion


class CenterPlacementMixin:
    def _center_move(self, x, y, z):
        position = PositionConstraint()
        position.header.frame_id = 'world'
        position.link_name = self._arm().tool
        position.weight = 1.0
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.005])
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
        pose.orientation.w = 1.0
        position.constraint_region.primitives = [sphere]
        position.constraint_region.primitive_poses = [pose]
        orientation = OrientationConstraint()
        orientation.header.frame_id = 'world'
        orientation.link_name = self._arm().tool
        q = world_down_quaternion(self.base_pose[2], getattr(self, '_place_yaw_bias', 0.0))
        (orientation.orientation.x, orientation.orientation.y,
         orientation.orientation.z, orientation.orientation.w) = q
        orientation.absolute_x_axis_tolerance = 0.07
        orientation.absolute_y_axis_tolerance = 0.07
        orientation.absolute_z_axis_tolerance = 0.07
        orientation.weight = 1.0
        goal = Constraints(position_constraints=[position], orientation_constraints=[orientation])
        # Constrain the endpoint to level. Requiring a narrow orientation tube
        # along the entire ten-joint approach prevents valid redundant paths.
        self.get_logger().info(f'center-slot combined plan goal ({x:.3f}, {y:.3f}, {z:.3f})')
        group = self._arm().group + '_with_torso'
        self._center_joint_path = None
        if getattr(self, '_center_local', False):
            names = list(self._arm().limits) + ['linear_Link', 'waist_pitch_Link', 'waist_yaw_Link']
            current = {name: self._joint_position(name) for name in names}
            if any(value is None for value in current.values()):
                return False
            bounds = Constraints()
            for name, value in current.items():
                radius = .10 if name == 'linear_Link' else .60
                bounds.joint_constraints.append(JointConstraint(
                    joint_name=name, position=float(value), tolerance_above=radius,
                    tolerance_below=radius, weight=1.0))
            solved = None
            for _ in range(4):
                request = GetPositionIK.Request()
                ik = request.ik_request
                ik.group_name, ik.ik_link_name = group, self._arm().tool
                ik.pose_stamped = PoseStamped()
                ik.pose_stamped.header.frame_id = 'world'
                ik.pose_stamped.pose.position = pose.position
                ik.pose_stamped.pose.orientation = orientation.orientation
                ik.robot_state.is_diff = True
                ik.robot_state.joint_state = copy.deepcopy(self.joint_state)
                self._stamp_chassis(ik.robot_state)
                ik.avoid_collisions = True
                ik.constraints = bounds
                ik.timeout.nanosec = 200000000
                future = self.ik.call_async(request)
                rclpy.spin_until_future_complete(self, future)
                result = future.result()
                if result is None or result.error_code.val != MoveItErrorCodes.SUCCESS:
                    continue
                positions = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
                if all(name in positions and abs(positions[name]-current[name]) <=
                       (.10 if name == 'linear_Link' else .60) for name in names):
                    solved = positions
                    break
            if solved is None:
                self.get_logger().warn('the center descent has no nearby collision-free combined inverse solution; keeping the current pose')
                return False
            goal = Constraints()
            for name in names:
                tolerance = .003 if name == 'linear_Link' else .01
                goal.joint_constraints.append(JointConstraint(
                    joint_name=name, position=float(solved[name]), tolerance_above=tolerance,
                    tolerance_below=tolerance, weight=1.0))
            self._center_joint_path = bounds
        try:
            ok = self._move(group, goal, 0.12)
        finally:
            self._center_joint_path = None
        self.waist_yaw = self._joint_position('waist_yaw_Link') or 0.0
        self.waist_pitch = self._joint_position('waist_pitch_Link') or 0.0
        return ok and self._wait_tool(x, y, z, timeout=4.0, tolerance=0.02)

    def _reach_ninth(self, x, y, z):
        if not self._arm().holding:
            return False
        # Fold the empty arm with collision checking before moving the torso.
        side = 'left' if self._arm().group == 'left_arm' else 'right'
        other = 'right' if side == 'left' else 'left'
        if self._arms[other].holding:
            self.get_logger().error('the center-slot check requires the other hand to be empty')
            return False
        self._use(other)
        angles = (1.190, 1.046, -.319, -2.338, .444, -.598, -.299)
        tag = 'L' if other == 'left' else 'R'
        tuck = {f'Link{i}_{tag}_joint': a * (-1 if other == 'right' and i % 2 else 1)
                for i, a in enumerate(angles, 1)}
        tucked = self._arm_at(tuck, .03) or self._move_named_joints(tuck)
        self._use(side)
        if not tucked:
            return False
        self._center_local = False
        # A quarter-turned carton can twist the cup either way; the wrist
        # limit decides which one has a path, and the descent keeps it.
        bias = getattr(self, '_place_yaw_bias', 0.0)
        for candidate in ((bias, -bias) if abs(bias) > 1e-6 else (bias,)):
            self._place_yaw_bias = candidate
            if self._center_move(x, y, z + .18):
                break
        else:
            return False
        self._center_local = True
        step = .06
        for _ in range(24):
            pose = self._measured_tool()
            if pose is None:
                return False
            height = pose.position.z
            if height <= z + .012:
                break
            target = max(z, height - step)
            if not self._center_move(x, y, target):
                step /= 2.0
                self.get_logger().warn(f'center descent failed; reducing the step to {step * 1000:.1f} mm')
                if step < .005:
                    break
            else:
                after = self._measured_tool()
                if after is None or height - after.position.z < .002:
                    break
        pose = self._measured_tool()
        if pose is None or math.hypot(pose.position.x-x, pose.position.y-y) > .02:
            return False
        self.get_logger().info(
            f'lowest verified tool height for the center {pose.position.z:.3f},goal {z:.3f};'
            f'torso={self._lift_now():.3f},pitch={math.degrees(self.waist_pitch):.1f}°')
        return True

    def _release_center(self, slot, x, y, z):
        """Only measured stable, aligned boxes can use the gravity-settling fallback."""
        index = self._arm().box_index
        # Correct accumulated chassis/grasp error using the measured box,
        # rather than reusing the tool target from before the torso moved.
        for _ in range(3):
            box = self.box_poses.get(index)
            tool = self._measured_tool()
            if box is None or tool is None or not self._poses_fresh():
                break
            dx, dy = slot.x-box[0], slot.y-box[1]
            if math.hypot(dx, dy) <= .008:
                break
            tx = tool.position.x + dx
            ty = tool.position.y + dy
            if not self._center_move(tx, ty, tool.position.z):
                break
            x, y = tx, ty
            self.sleep(.3)
        previous = None
        stable_since = None
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            self.sleep(.1)
            pose = self.box_poses.get(index)
            if pose is None or not self._poses_fresh():
                stable_since = None
                continue
            try:
                tilt, yaw = pose_angles(pose)
            except ValueError:
                stable_since = None
                continue
            gap = pose[2] - slot.z
            # yaw is folded to [0, 90] degrees; a quarter-turned slot wants 90.
            yaw_error = abs(yaw - getattr(self, '_target_box_yaw', 0.0))
            aligned = (math.hypot(pose[0]-slot.x, pose[1]-slot.y) <= .02
                       and tilt <= math.radians(5) and yaw_error <= math.radians(5)
                       and -.01 <= gap <= .20)
            if not aligned:
                stable_since = None
            elif previous is not None and math.dist(previous[:3], pose[:3]) <= .002:
                if stable_since is None:
                    stable_since = time.monotonic()
                if time.monotonic() - stable_since >= .6:
                    break
            else:
                stable_since = None
            if stable_since is None:
                previous = tuple(pose)
        else:
            self.get_logger().error('the center box is not level, centered, and settled; keep the grasp')
            return False
        self.get_logger().info(f'the center box is measured level and settled, {gap*1000:.1f} mm above the support; releasing the cup')
        self.set_suction(False)
        self.sleep(3.0)
        pose = self.box_poses.get(index)
        if pose is None or not self._poses_fresh():
            return False
        actual = tuple(pose[:3])
        if not self._detach_at(slot.index, actual):
            return False
        tilt, _ = pose_angles(pose)
        landed = (math.hypot(actual[0]-slot.x, actual[1]-slot.y) <= .02
                  and abs(actual[2]-slot.z) <= .01 and tilt <= math.radians(5))
        self.get_logger().info(f'after releasing the center box, measured {actual},placement check={landed}')
        if not landed:
            return False
        # Keep the full torso chain active while lifting the empty cup away.
        current = self._measured_tool()
        if current is None:
            return False
        released_height = current.position.z
        self._center_move(x, y, released_height + .10)
        return self._center_clearance(x, y, released_height)

    def _center_clearance(self, x, y, released_height):
        pose = self._measured_tool()
        if pose is None:
            return False
        rise = pose.position.z - released_height
        horizontal = math.hypot(pose.position.x-x, pose.position.y-y)
        clear = rise >= .06 and horizontal <= .04
        self.get_logger().info(
            f'center retreat measured lift {rise*1000:.1f} mm, lateral offset '
            f'{horizontal*1000:.1f} mm, clearance check={clear}')
        return clear
