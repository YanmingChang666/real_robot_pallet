"""Pick from one fixed station and place onto the pallet pattern.

Isaac Sim plays ``wheel_robot_suction_stack_riser.usda``. The node plans with
MoveIt. It picks one box, waits for the next box at the same stand, picks
that one with the other hand, drives to the pallet, and sets the two down
one after the other.

Real NX hardware (in progress)
------------------------------
* Chassis navigation already uses ``isaac_wheel_*`` → ``linkhou_swerve_bridge``.
* Dual-arm / torso: run ``tools/eai_bridge.sh`` and command via
  ``/eai/arm_command`` / ``/eai/torso_command`` (HTTP to EAI-PX :8800).
* Suction topics ``left_suction_cmd`` / ``right_suction_cmd`` are accepted by
  the bridge in **simulate** mode only until real IO is wired.
* Full MoveIt → EAI trajectory replacement is not done yet; use
  ``navigate_only:=true`` for chassis-only trials on the real robot.
"""

import math
import random
import xml.etree.ElementTree as ET

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseStamped, Transform, TransformStamped, Vector3
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AllowedCollisionMatrix,
    AttachedCollisionObject,
    CollisionObject,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PlanningSceneComponents,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene, GetPlanningScene, GetPositionFK, GetPositionIK, GetStateValidity,
)
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import JointState, MultiDOFJointState
from tf2_ros import TransformBroadcaster
from wheel_robot_nav.kinematics import MODULES, steer_error, twist_to_wheels
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, Int32, String

from wheel_robot_stack.handling import (
    overlaps_station, pickup_pose_ok, pose_angles, signed_box_yaw, relative_pose, world_down_quaternion, orientation_distance, rotation_matrix,
)

from wheel_robot_stack.smooth_path import densify_path, joint_timeline

from wheel_robot_stack.pattern import (
    APPROACH_HEIGHT,
    ArmPlan,
    BOX,
    GRIP_POINT,
    LIFT_LIMIT,
    STAND_SIZE,
    Slot,
    carry_pairs,
    center_place_plan,
    side_place_plan,
    shoulder_world,
    carried_offset,
    lift_for_tool_z,
    pallet_center,
    pallet_size,
    pallet_slots,
    drive_leg,
    nav_trips,
    pick_plan,
    pickup_box_top,
    unreachable_slots,
    with_center_slots,
    pickup_center,
    route_around,
    route_distance,
    NoBasePose,
    stand_center,
    tool_z_for_pick,
    under_slot,
)

# MoveIt still carries the Robotiq meshes. In the suction stage those prims are
# inactive, so the wrist and gripper may overlap the box at the seal pose.
EE_LINKS = ["Link5_L", "Link6_L", "Link7_L", "tool0_L"]
GRIPPER_LINKS = [
    "left_robotiq_coupler",
    "left_robotiq_85_base_link",
    "left_robotiq_85_left_finger_link",
    "left_robotiq_85_left_finger_tip_link",
    "left_robotiq_85_left_inner_knuckle_link",
    "left_robotiq_85_left_knuckle_link",
    "left_robotiq_85_right_finger_link",
    "left_robotiq_85_right_finger_tip_link",
    "left_robotiq_85_right_inner_knuckle_link",
    "left_robotiq_85_right_knuckle_link",
    "right_robotiq_coupler",
    "right_robotiq_85_base_link",
    "right_robotiq_85_left_finger_link",
    "right_robotiq_85_left_finger_tip_link",
    "right_robotiq_85_right_finger_link",
    "right_robotiq_85_right_finger_tip_link",
    "right_robotiq_85_left_inner_knuckle_link",
    "right_robotiq_85_right_inner_knuckle_link",
    "right_robotiq_85_left_knuckle_link",
    "right_robotiq_85_right_knuckle_link",
]
ARM_LIMITS = {
    "Link1_L_joint": (-3.11, 3.11),
    "Link2_L_joint": (-2.09, 2.09),
    "Link3_L_joint": (-3.11, 3.11),
    "Link4_L_joint": (-2.53, 1.05),
    "Link5_L_joint": (-3.11, 3.11),
    "Link6_L_joint": (-1.05, 1.05),
    "Link7_L_joint": (-1.57, 1.57),
}
ARM_LIMITS_R = {name.replace("_L_", "_R_"): bounds for name, bounds in ARM_LIMITS.items()}
# Downward cup, elbow on the arm's own side. Joints 1, 3, 5 and 7 flip
# sign on the right; 2, 4 and 6 keep the same number because those axes
# already point the opposite way.
_OUTBOARD_LEFT = (1.190, 1.046, -0.319, -2.338, 0.444, -0.598, -0.299)


# Lifts tried for the hover pose over a slot, highest first. The highest one the arm can
# reach leaves the descent to the prismatic joint alone.
PLACE_HOVER_LIFTS = (0.28, 0.20, 0.12, 0.06, 0.0)
# Forward waist pitches tried, smallest first, when the upright arm cannot
# reach the pickup seal (negative leans the chest toward the stand).
# From the 20 cm pickup stop the seal has no inverse solution until the
# chest leans about -0.70 rad. -0.40 rad can hover but cannot touch the box.
PICK_LEANS = (-0.20, -0.40, -0.55, -0.70, -0.85, -1.00)


class _Arm:
    """One suction arm: its joints, cup, and the box it is currently holding."""

    def __init__(self, name, limits):
        tag = "L" if name == "left" else "R"
        self.name = name
        self.limits = limits
        self.group = f"{name}_arm"
        self.tool = f"tool0_{tag}"
        self.ee = [f"Link5_{tag}", f"Link6_{tag}", f"Link7_{tag}", self.tool]
        self.upper = [f"Link{index}_{tag}" for index in range(1, 5)]
        self.touch = [self.tool, f"Link7_{tag}", f"Link6_{tag}", f"Link5_{tag}"]
        self.carried = f"carried_{name}"
        self.seed = None
        self.holding = False
        self.grip = None
        self.grip_time = None
        self.box_drop = carried_offset()
        self.box_index = None
        self.publisher = None
        self.trajectory = None


from .center_place import CenterPlacementMixin


class StackBoxes(CenterPlacementMixin, Node):
    def __init__(self):
        super().__init__("stack_boxes")
        self.declare_parameter("reach", 0.40)
        self.declare_parameter("max_boxes", 0)
        self.declare_parameter("start_layer", 0)
        self.declare_parameter("only_center", False)
        self.declare_parameter("ninth", False)
        self.declare_parameter("preplaced_ring", False)
        self.declare_parameter("film_gap", False)
        self.declare_parameter("execute", True)
        self.declare_parameter("navigate_only", False)
        self.declare_parameter("navigate_dwell", 1.0)
        self.declare_parameter("resume", False)
        # Work done while the chassis is still driving: solve the hover lift for the
        # next place, and spawn the next pickup box before the drive back.
        self.declare_parameter("prefetch_place", True)
        self.declare_parameter("early_spawn", True)
        self.ready_index = None
        self.scene_ids = []
        self.world_boxes = []
        self.joint_state = None
        self.wheel_state = None
        self.box_poses = {}
        self.box_pose_serial = 0
        self.box_pose_time = None
        self.place_path = []
        self.pick_clearance = False
        self.place_supports = set()
        self.base_pose = None
        self.base_height = 0.0
        self.base_quat = None
        self.home_pose = None
        self.steer_hold = [0.0, 0.0, 0.0, 0.0]
        self.side = "left"
        self.waist_yaw = 0.0
        self.waist_pitch = 0.0
        self.ninth = False
        self.resume = False
        self.navigate_only = False
        # Off for the 3x3 stack. The 11-box stack turns both on: every park
        # faces its cell square to the pallet edge (translate, then turn in
        # place), and every slot uses the torso-lean place.
        self.face_cells = False
        self.lean_every_slot = False
        self._arms = {
            "left": _Arm("left", ARM_LIMITS),
            "right": _Arm("right", ARM_LIMITS_R),
        }
        for name, topic in (("left", "left_suction_cmd"), ("right", "right_suction_cmd")):
            self._arms[name].publisher = self.create_publisher(Bool, topic, 10)
            self._arms[name].trajectory = ActionClient(
                self,
                FollowJointTrajectory,
                f"/{name}_arm_controller/follow_joint_trajectory",
            )
        self.spawn = self.create_publisher(Int32, "stack_spawn", 10)
        self.steer_pub = self.create_publisher(JointState, "isaac_wheel_steer", 10)
        self.drive_pub = self.create_publisher(JointState, "isaac_wheel_drive", 10)
        self.create_subscription(Int32, "stack_box_ready", self._on_ready, 10)
        self.create_subscription(Bool, "left_suction_holding", lambda msg: self._on_grip("left", msg), 10)
        self.create_subscription(Bool, "right_suction_holding", lambda msg: self._on_grip("right", msg), 10)
        self.create_subscription(String, "stack_box_poses", self._on_box_poses, 10)
        self.create_subscription(JointState, "joint_states", self._on_joints, 10)
        self.create_subscription(JointState, "isaac_joint_states", self._on_wheels, 10)
        self.create_subscription(Odometry, "ground_truth_odom", self._on_odom, 10)
        self.move = ActionClient(self, MoveGroup, "move_action")
        self.torso_traj = ActionClient(
            self, FollowJointTrajectory, "/torso_controller/follow_joint_trajectory"
        )
        self.scene = self.create_client(ApplyPlanningScene, "apply_planning_scene")
        self.get_scene = self.create_client(GetPlanningScene, "get_planning_scene")
        self.ik = self.create_client(GetPositionIK, "compute_ik")
        self.fk = self.create_client(GetPositionFK, "compute_fk")
        self.validity = self.create_client(GetStateValidity, "check_state_validity")
        self.tf = TransformBroadcaster(self)
        self._tf_logged = False

    def _arm(self):
        return self._arms[self.side]

    def _use(self, name):
        self.side = name
        return self._arm()

    def _on_ready(self, msg):
        self.ready_index = int(msg.data)

    def _on_joints(self, msg):
        self.joint_state = msg

    def _on_wheels(self, msg):
        self.wheel_state = msg

    def _on_odom(self, msg):
        quat = msg.pose.pose.orientation
        # Full yaw. The w/z-only form treats a small roll as a heading and the
        # first wheel command then strafes left of the stand.
        yaw = math.atan2(
            2.0 * (quat.w * quat.z + quat.x * quat.y),
            1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z),
        )
        self.base_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        self.base_height = float(msg.pose.pose.position.z)
        self.base_quat = (float(quat.x), float(quat.y), float(quat.z), float(quat.w))
        self._publish_ground_truth_tf()

    def _already_at_pickup(self):
        """The chassis is already on the stand centreline, so do not nudge it.

        The nominal stop is a few centimetres to the left of a settled Isaac
        pose. Driving that gap slides the real robot off the box and every
        later target is then planned from the wrong place.
        """
        if self.base_pose is None:
            return False
        yaw_error = abs(math.atan2(
            math.sin(self.base_pose[2] - self.pickup_base[2]),
            math.cos(self.base_pose[2] - self.pickup_base[2]),
        ))
        distance = math.dist(self.base_pose[:2], self.pickup_base[:2])
        if distance > 0.12 or yaw_error > 0.12:
            return False
        self._stop_wheels()
        self.get_logger().info(
            f"chassis already on the pickup centreline at ({self.base_pose[0]:.3f}, {self.base_pose[1]:.3f})"
            f" yaw {self.base_pose[2]:.3f}; not driving toward ({self.pickup_base[0]:.3f}, {self.pickup_base[1]:.3f})"
        )
        return True

    def _publish_ground_truth_tf(self):
        """Show Isaac chassis motion in RViz (ground_truth_odom does not publish TF)."""
        if self.base_pose is None:
            return
        x, y, _yaw = self.base_pose
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = "world"
        transform.child_frame_id = "base_link"
        transform.transform.translation.x = float(x)
        transform.transform.translation.y = float(y)
        transform.transform.translation.z = float(self.base_height)
        if self.base_quat is None:
            transform.transform.rotation.w = 1.0
        else:
            (
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ) = self.base_quat
        self.tf.sendTransform(transform)
        if not self._tf_logged:
            self._tf_logged = True
            self.get_logger().info(
                "publishing world→base_link from ground_truth_odom, including height."
                "RViz Fixed Frame is world, so the model follows the Isaac chassis."
            )

    def sleep(self, seconds):
        end = self.get_clock().now() + Duration(seconds=seconds)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_servers(self):
        if not self.move.wait_for_server(timeout_sec=30.0):
            self.get_logger().error("timed out waiting for MoveIt move_action. start isaac_moveit. launch.py.")
            return False
        if not self.scene.wait_for_service(timeout_sec=30.0):
            self.get_logger().error("timed out waiting for apply_planning_scene.")
            return False
        for arm in self._arms.values():
            if not arm.trajectory.wait_for_server(timeout_sec=30.0):
                self.get_logger().error(f"timed out waiting for {arm.name} arm trajectory. wait for the controllers before placing boxes.")
                return False
        if not self.torso_traj.wait_for_server(timeout_sec=30.0):
            self.get_logger().error("timed out waiting for lift trajectory. wait for the controllers before placing boxes.")
            return False
        return True

    def _relax_start_tolerance(self):
        """Let execution start when the sampled joints differ by a few degrees.

        The running move_group keeps 0.01 rad until this parameter is set.
        A fresh isaac_moveit launch also reads it from moveit_controllers.yaml.
        """
        client = self.create_client(
            SetParameters, "/moveit_simple_controller_manager/set_parameters"
        )
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(
                "The start tolerance was not changed. If the arm descent immediately reports -4, restart isaac_moveit. launch.py."
            )
            self._loosen_tracking()
            return
        request = SetParameters.Request()
        for name, value in (
            ("trajectory_execution. allowed_start_tolerance", 0.05),
            # A short descent is only ~1.5 s on paper. The default 1.2x + 0.5 s
            # cancels it while the cup is still in the air (error -6).
            ("trajectory_execution. allowed_execution_duration_scaling", 4.0),
            ("trajectory_execution. allowed_goal_duration_margin", 3.0),
        ):
            parameter = Parameter()
            parameter.name = name
            parameter.value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=value)
            request.parameters.append(parameter)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        if result is None or not result.results or not all(item.successful for item in result.results):
            self.get_logger().warn("the execution time limit was not written into MoveIt. if the descent reports -6, restart isaac_moveit. launch.py.")
        else:
            self.get_logger().info("trajectory start tolerance 0.05 rad, execution time limit 4 times plus 3 s")
        self._loosen_tracking()

    def _loosen_tracking(self):
        """The 0.08 rad / 1.5 s goal aborts a descent while the cup is still in the air.

        Isaac lags the joint command. The action then returns -4 and the arm
        stops on the joint-space arc, beside the box. The tool pose is checked
        after the motion, so this tolerance only has to let the trajectory finish.
        """
        arms = {
            "left_arm_controller": {f"Link{i}_L_joint": 0.15 for i in range(1, 8)},
            "right_arm_controller": {f"Link{i}_R_joint": 0.15 for i in range(1, 8)},
            "torso_controller": {
                "linear_Link": 0.03,
                "waist_pitch_Link": 0.15,
                "waist_yaw_Link": 0.15,
            },
        }
        for controller, goals in arms.items():
            if not self._set_goals(controller, goals, 6.0):
                return
        self.get_logger().info("joint arrival tolerance 0.15 rad, arrival wait 6 s")

    def _set_goals(self, controller, goals, goal_time):
        client = self.create_client(SetParameters, f"/{controller}/set_parameters")
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(f"not connected to {controller},the descent can still be cut off by 1.5 s arrival timeout.")
            return False
        request = SetParameters.Request()

        def add(name, value):
            parameter = Parameter()
            parameter.name = name
            parameter.value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=value)
            request.parameters.append(parameter)

        add("constraints. goal_time", goal_time)
        for joint, goal in goals.items():
            add(f"constraints.{joint}.goal", goal)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        if result is None or not result.results or not all(item.successful for item in result.results):
            self.get_logger().warn(f"{controller} goal tolerance was not changed.")
            return False
        return True

    def wait_ready(self, index, timeout):
        end = self.get_clock().now() + Duration(seconds=timeout)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.ready_index == index:
                return True
        return False

    def wait_scene(self, timeout):
        """Return the box index Isaac is publishing, whatever it currently is."""
        end = self.get_clock().now() + Duration(seconds=timeout)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.ready_index is not None:
                return self.ready_index
        return None

    def _on_grip(self, name, msg):
        self._arms[name].grip = bool(msg.data)
        self._arms[name].grip_time = self.get_clock().now()

    def _on_box_poses(self, msg):
        poses = {}
        for part in msg.data.split(";"):
            if ":" not in part:
                continue
            index, xyz = part.split(":", 1)
            values = xyz.split(",")
            if len(values) not in (3, 7):
                continue
            try:
                poses[int(index)] = tuple(float(value) for value in values)
            except ValueError:
                continue
        if poses:
            self.box_poses = poses
            self.box_pose_serial += 1
            self.box_pose_time = self.get_clock().now()

    def _apply_measured_boxes(self):
        """Replace planned centers with the prim centers Isaac is simulating."""
        if not self.box_poses:
            return
        updated = []
        for name, center, size in self.world_boxes:
            measured = None
            if name.startswith("placed_"):
                measured = self.box_poses.get(int(name.split("_", 1)[1]))
            if measured is not None:
                position = measured[:3]
                shift = math.dist(position, center[:3])
                if shift > 0.01:
                    self.get_logger().info(
                        f"{name} measured ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}),"
                        f"off the plan by {shift * 100:.1f} cm"
                    )
                center = position
            updated.append((name, center, size))
        self.world_boxes = updated

    def _measured_support(self, slot):
        """Height of what a slot rests on, from the simulated prim poses.

        The slot keeps its planned x and y. Only z comes from the highest
        placed box that overlaps the slot. Following a box that landed off
        the grid would copy that miss into the next layer.
        """
        top = None
        for name, center, _size in self.world_boxes:
            if not name.startswith("placed_"):
                continue
            if center[2] > slot.z - 0.03:
                continue
            if not under_slot(slot, center):
                continue
            if top is None or center[2] > top:
                top = center[2]
        if top is None:
            return None
        return (slot.x, slot.y, top)

    def set_suction(self, closed):
        message = Bool()
        message.data = bool(closed)
        publisher = self._arm().publisher
        for _ in range(3):
            publisher.publish(message)
            self.sleep(0.1)

    def _wait_holding(self, timeout=1.8, stable=0.4):
        """True when the cup reports a real grip, False if it stays open.

        None means Isaac never published left_suction_holding. The command
        topic alone cannot tell a missed seal from a grip.
        """
        self._arm().grip = None
        deadline = self.get_clock().now() + Duration(seconds=timeout)
        since = None
        while rclpy.ok() and self.get_clock().now() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._arm().grip is True:
                if since is None:
                    since = self.get_clock().now()
                elif self.get_clock().now() - since >= Duration(seconds=stable):
                    return True
            else:
                since = None
            self.sleep(0.05)
        if self._arm().grip is None:
            return None
        return False

    def _pulse_suction(self):
        # The graph ignores a repeated True. Open, then close, at contact.
        self.set_suction(False)
        self.sleep(0.3)
        self.set_suction(True)

    def _align_suction_contact(self):
        """Position the real grip query above the real box, without pressing it.

        Read the actual Isaac query transform, including articulation and
        wheel settling, rather than estimating it from URDF FK.
        """
        commanded_lift = self._lift_now()
        commanded_tool_z = None
        for _ in range(10):
            tool=self._measured_tool()
            box=self.box_poses.get(self.pick_prim)
            if tool is None or box is None or not self._poses_fresh():
                return False
            point = self.box_poses.get(-1 if self.side == "left" else -2)
            if point is None:
                self.get_logger().error("missing Isaac measured suction-sense feedback, reopen the updated riser scene")
                return False
            down=rotation_matrix(point)[2][0]
            point_z=point[2]
            if down > -.95:
                self.get_logger().error("the cup is not pointing down; not grasping")
                return False
            if not pickup_pose_ok(box,pickup_center(),BOX):
                tilt, yaw = pose_angles(box)
                center = pickup_center()
                offset = math.hypot(box[0] - center[0], box[1] - center[1])
                self.get_logger().error(
                    f"the box shifted or tilted during the approach: tilt {math.degrees(tilt):.1f}°,"
                    f"yaw {math.degrees(yaw):.1f}°,planar {offset * 100:.1f} cm,"
                    f"height {(box[2] - center[2]) * 100:.1f} cm"
                )
                return False
            miss_x = point[0] - box[0]
            miss_y = point[1] - box[1]
            if (abs(miss_x) > BOX[0] / 2 - 0.03 or abs(miss_y) > BOX[1] / 2 - 0.03):
                # The joint reading can already be over the box while the
                # physical query point is still outside the top. Slide the cup
                # by that measured miss instead of aborting the pick.
                self.get_logger().warn(
                    f"the suction sense point is outside the box top {miss_x * 100:.1f}, {miss_y * 100:.1f} cm, slide the cup over"
                )
                solved = self._solve_arm(
                    tool.position.x - miss_x,
                    tool.position.y - miss_y,
                    tool.position.z,
                    max_joint_delta=0.6,
                    fixed_lift=self._lift_now(),
                )
                if solved is None or not self._follow_arm(
                    {name: solved[name] for name in self._arm().limits}, 0.25
                ):
                    self.get_logger().error("the suction sense point is not inside the box top, the cup cannot move there either")
                    return False
                continue
            gap=point_z-(box[2]+BOX[2]/2)
            self.get_logger().info(f"suction sense point is this far from the box top {gap*1000:.1f} mm")
            if .002 <= gap <= .012:
                return True
            correction=.006-gap
            if abs(correction) > .08:
                self.get_logger().error("contact error is too large; no large correction")
                return False
            step=max(-.025,min(.025,correction))
            commanded_lift += step
            if 0.0 <= commanded_lift <= LIFT_LIMIT:
                if not self._follow_lift(commanded_lift,.06):
                    return False
            else:
                # At the lift limit use short, collision-checked arm moves.
                # Accumulate the command so steady actuator bias does not
                # cancel the same small correction on every iteration.
                commanded_lift=self._lift_now()
                if commanded_tool_z is None:
                    commanded_tool_z=tool.position.z
                commanded_tool_z += step
                solved=self._solve_arm(tool.position.x,tool.position.y,commanded_tool_z,
                                       .45,fixed_lift=self._lift_now())
                if solved is not None:
                    if not self._follow_arm(solved,.2):
                        return False
                else:
                    # Before closing, an alternative elbow is permissible,
                    # but it must go through MoveIt's full path validation.
                    solved=self._solve_arm(tool.position.x,tool.position.y,commanded_tool_z,
                                           fixed_lift=self._lift_now())
                    if solved is None or not self._move_named_joints(
                        {name:solved[name] for name in self._arm().limits}
                    ):
                        return False
        self.get_logger().error("the suction sense point is not above the box top 2-12 mm, stop the grasp")
        return False

    def _grasp(self, x, y, z):
        """Close only after measured clearance is set; verify a stable seal."""
        del x,y,z
        for attempt in range(3):
            self.set_suction(False)
            if not self._align_suction_contact():
                return False
            self._pulse_suction()
            held=self._wait_holding(timeout=2.5,stable=1.0)
            if held is True:
                self.get_logger().info("the cup is holding the box steadily")
                return True
            if held is None:
                self.get_logger().error("no suction feedback; stop the pick")
                return False
            self.get_logger().warn(f"grasp was not held; recheck the gap, attempt {attempt+1} ")
        self.set_suction(False)
        return False

    def run(self):
        reach = float(self.get_parameter("reach").value)
        max_boxes = int(self.get_parameter("max_boxes").value)
        start_layer = int(self.get_parameter("start_layer").value)
        only_center = bool(self.get_parameter("only_center").value)
        self.ninth = bool(self.get_parameter("ninth").value)
        film_gap = bool(self.get_parameter("film_gap").value)
        if film_gap or self.ninth:
            only_center = True
        execute = bool(self.get_parameter("execute").value)
        self.resume = bool(self.get_parameter("resume").value)
        self.navigate_only = bool(self.get_parameter("navigate_only").value)
        if self.navigate_only:
            self._run_navigation()
            return
        forced_center = None
        slots = self._stack_slots(reach)
        preplaced = 0
        if only_center:
            slot, plan = center_place_plan(0)
            slots = [slot]
            forced_center = (slot, plan)
        if start_layer > 0:
            preplaced = sum(1 for slot in slots if slot.layer < start_layer)
            slots = [slot for slot in slots if slot.layer >= start_layer]
        if self.ninth and bool(self.get_parameter("preplaced_ring").value):
            # The 3x3 center is box 9 after 8 neighbors. The 11-box layer
            # sets ring_count to 10 and leaves the middle box for this path.
            preplaced = int(getattr(self, "ring_count", 8))
        elif not only_center and not self.lean_every_slot:
            # Centers are inserted after the layer filter so a resumed layer
            # still expects the eight upright boxes the scene already has.
            slots = with_center_slots(slots)
        preplaced = self._preplaced_count(preplaced)
        if max_boxes > 0:
            slots = slots[:max_boxes]
        if not slots:
            self.get_logger().error("no stack slot is inside reach.")
            return
        skipped = () if only_center or self.lean_every_slot else unreachable_slots(reach)
        if skipped:
            self.get_logger().info(
                "An upright pose cannot reach the center of a layer. After the eight surrounding slots are placed, "
                "this slot is placed with torso pitch and the arm together, on the same path as the center slot when ninth:=true."
            )
        if preplaced:
            self.get_logger().info(
                f"{preplaced} boxes are already placed in the {start_layer} layers below. "
                f"Starting at layer {start_layer + 1}, this layer has {len(slots)}."
            )
        self.get_logger().info(
            f"stacking {len(slots)} boxes, pickup {pickup_center()},pallet center {pallet_center()}"
        )
        for slot in slots:
            kind = ",center of this layer, placed with torso pitch" if slot.center else ""
            self.get_logger().info(
                f"slot {slot.index} layer {slot.layer} at ({slot.x:.3f}, {slot.y:.3f}, {slot.z:.3f}){kind}"
            )
        if not execute:
            return
        if not self.wait_for_servers():
            return
        self._relax_start_tolerance()
        self._load_srdf_pairs()
        if not self._publish_collision_matrix():
            return
        # The suction graph ignores the first sample. Register open before the first close.
        # A resume keeps whichever cup is already holding; opening it drops the box.
        if self.resume:
            ready = self.wait_scene(20.0)
            self.sleep(0.4)
        if not self.resume:
            for name in ("left", "right"):
                self._use(name)
                self.set_suction(False)
            self._use("left")
            # A leftover stack_spawn value is what made Play create box_1 on top of
            # box_0. Publish 0 so the spawner treats the next index as a new command.
            clear = Int32()
            clear.data = 0
            for _ in range(5):
                self.spawn.publish(clear)
                self.sleep(0.05)
            ready = self.wait_scene(20.0)
        else:
            for name in ("left", "right"):
                if self._arms[name].grip:
                    self.get_logger().info(
                        f"{'left hand' if name == 'left' else 'right hand'}the cup is still closed; do not release when resuming"
                    )
                    continue
                self._use(name)
                self.set_suction(False)
            self._use("left")
        if ready is None:
            self.get_logger().error(
                "did not receive stack_box_ready. open wheel_robot_suction_stack.usd and keep Play."
            )
            return
        if self.resume:
            self.get_logger().info(f"resuming from the scene, pickup index {ready}")
        elif ready != preplaced:
            if self.lean_every_slot:
                self.get_logger().error(
                    f"the stand carton is box_{ready}, but start_slot is {preplaced}. They must match: "
                    f"either pass start_slot:={ready} to continue this scene (slots 0..{ready - 1} are on the pallet), "
                    f"or restart Isaac with ELEVEN_START={preplaced} python play_eleven.py. "
                    "Opening wheel_robot_apriltag.usda directly, or play_eleven.py without ELEVEN_START, gives box_10."
                )
            elif preplaced == 0:
                self.get_logger().error(
                    f"the pickup index is already {ready}:on the stand box_0 is still there, a leftover spawn command from the last run stacked another box."
                    "stop and reopen wheel_robot_suction_stack.usd, then press Play."
                )
            else:
                self.get_logger().error(
                    f"the pickup box index is {ready},from layer {start_layer + 1} expected box_{preplaced}."
                )
            return
        if not self._wait_base(5.0):
            self.get_logger().error("did not receive ground_truth_odom. keep the scene Play, so the chassis can drive up to the pallet.")
            return
        self.home_pose = self.base_pose
        self.world_boxes = [
            ("pallet", pallet_center(), pallet_size()),
            ("stand", stand_center(), STAND_SIZE),
            ("pickup", pickup_center(), BOX),
        ]
        if preplaced and not self._remember_preplaced(preplaced):
            return
        if not self.resume and not self._clear_stale_carry():
            self.get_logger().warn("could not confirm that no carried box is left attached in MoveIt")
        if self.resume:
            filled = self._filled_from_scene(slots)
            if filled is None:
                return
            self._filled_slots = filled
            slots = [slot for slot in slots if slot.index not in filled]
            if not slots:
                self.get_logger().info("every slot still to be placed is already on the pallet.")
                return
            self.get_logger().info(
                f"slots already on the pallet {sorted(filled)},continuing with the remaining {len(slots)} boxes"
            )
        if not self._sync_scene():
            self.get_logger().error("the planning scene was not written.")
            return
        if self.resume and not self._adopt_held_box():
            return
        pallet = pallet_center()
        pickup = pickup_center()
        self.get_logger().info(
            f"pallet center ({pallet[0]:.3f}, {pallet[1]:.3f}, {pallet[2]:.3f}),"
            f"pickup box center ({pickup[0]:.3f}, {pickup[1]:.3f}, {pickup[2]:.3f})"
        )
        self.pickup_base = pick_plan("left").base
        if forced_center is not None:
            slot, plan = forced_center
            if film_gap:
                self.get_logger().info(
                    "Full-flow recording: pick the box on the stand first, face the pallet, extend the cup as far as it will go, and stop, "
                    "then park parallel on the side and extend once more. The center slot is not placed."
                )
            if self.ninth and plan.arm != "left":
                plan = ArmPlan("left", plan.base, plan.waist, plan.distance)
            lean = "lean the left hand that is holding the box, then place." if self.ninth else "the torso stays upright."
            number = int(getattr(self, "center_label", 9))
            self.get_logger().info(
                f"place only the center box of layer {slot.layer + 1}(number {number} at ({slot.x:.3f}, {slot.y:.3f}, {slot.z:.3f}),"
                f"{'left hand' if plan.arm == 'left' else 'right hand'}nearest shoulder distance {plan.distance:.2f} m.{lean}"
            )
            pairs = [[(slot, plan)]]
        elif self.lean_every_slot:
            # One box per trip: each slot has its own park facing the cell.
            try:
                pairs = [[(slot, self._slot_plan(slot))] for slot in slots]
            except NoBasePose as error:
                self.get_logger().error(str(error))
                return
        else:
            try:
                pairs = []
                reachable = []

                def flush_reachable():
                    nonlocal reachable
                    if not reachable:
                        return
                    pairs.extend(carry_pairs(reachable, reach, self.pickup_base))
                    reachable = []

                for slot in slots:
                    if not slot.center:
                        reachable.append(slot)
                        continue
                    flush_reachable()
                    _center, plan = center_place_plan(slot.layer)
                    plan = ArmPlan("left", plan.base, plan.waist, plan.distance)
                    pairs.append([(slot, plan)])
                flush_reachable()
            except NoBasePose as error:
                self.get_logger().error(str(error))
                return
        if self.ninth and self.resume and self._arms[plan.arm].holding:
            success = self._place_held(slot, plan)
            self.get_logger().info(f"layer-1 center retest finished, success={success}")
            return
        picked = preplaced
        for batch_index, batch in enumerate(pairs):
            description = ",".join(
                f"slot {slot.index} with{('left hand' if plan.arm == 'left' else 'right hand')} "
                f"shoulder distance {plan.distance:.2f} m"
                for slot, plan in batch
            )
            self.get_logger().info(f"pick then place on the same trip:{description}")
            trip = [self.pickup_base, *(plan.base for _,plan in batch), self.pickup_base]
            distance = sum(route_distance(a,b) for a,b in zip(trip,trip[1:]))
            self.get_logger().info(f"planned distance this trip including the return {distance:.2f} m; the chassis stays still while both boxes are picked")
            if not self._already_at_pickup():
                if not self._drive_to_pickup():
                    self.get_logger().warn("could not reach the pickup; skip this trip and continue")
                    continue
            self.pickup_anchor = self.base_pose
            if self.resume and self._stand_box_index() is None:
                nxt = int(self.ready_index) + 1
                self.get_logger().info(f"the stand is empty; spawn box_{nxt} and start")
                if not self._spawn_box(nxt):
                    return
            # Both cups use the same base and waist pose. Pick left first to
            # keep the order consistent while the placement order stays routed.
            pick_order = sorted(batch, key=lambda item:item[1].arm != "left")
            for offset, (slot, plan) in enumerate(pick_order):
                later = any(
                    not (self._arms[later_plan.arm].holding and self._hand_still_has_box(later_plan.arm))
                    for _, later_plan in pick_order[offset + 1:]
                )
                # Travel height lifts the shared column. The next hand then
                # cannot reach the stand, and raising further makes it worse.
                self._defer_travel = later
                if self._arms[plan.arm].holding and self._hand_still_has_box(plan.arm):
                    self.get_logger().info(
                        f"slot {slot.index} "
                        f"{'left hand' if plan.arm == 'left' else 'right hand'}already holding a box, not grasping again"
                    )
                    continue
                if not self._pick_or_replace(slot, plan):
                    self.get_logger().error(
                        f"number {slot.index} slot failed to pick several times; skip it and continue"
                    )
                    continue
                picked += 1
                if offset == 0 and len(batch) > 1:
                    # The stand index is the spawner's ready count, not how
                    # many picks this process has counted. A resumed run
                    # starts counting at 0 while box_8 is already the next one.
                    if not self._spawn_box(int(self.ready_index) + 1):
                        self.get_logger().warn("the next box was not spawned, place this one first, then come back and respawn")
            self._defer_travel = False
            for slot, plan in batch:
                if film_gap:
                    self._film_shortfall(slot)
                    return
                if not self._arms[plan.arm].holding:
                    self.get_logger().warn(
                        f"number {slot.index} slot has no box in hand, spawn another box at the initial pose and place it"
                    )
                    if (self._replenish_at_pickup()
                            and self._pick_from_stand(plan.arm)
                            and self._place_held(slot, plan)):
                        continue
                    self._forget_held(plan.arm)
                    self.get_logger().error(
                        f"number {slot.index} slot still not placed after a respawn; skip it and continue"
                    )
                    continue
                if self.ninth:
                    success = self._place_held(slot, plan)
                    self.get_logger().info(f"center-box check finished, success={success}")
                    return
                if slot.center or self.lean_every_slot:
                    self._placing_center = True
                    try:
                        success = self._place_held(slot, plan)
                    finally:
                        self._placing_center = False
                    tucked = self._stand_up_after_center()
                    if self.lean_every_slot and not tucked:
                        self.get_logger().error(
                            "the arm is not tucked after the place; stopping here instead of driving with it out. "
                            f"Resume with start_slot:={slot.index + 1} once the arm is home."
                        )
                        return
                    if success:
                        what = "slot" if self.lean_every_slot and not slot.center else "the center slot"
                        self.get_logger().info(f"placed {what} {slot.index}")
                    else:
                        self.get_logger().error(
                            f"number {slot.index} the center slot was not placed with the pitch motion, later slots continue"
                        )
                        if self._hand_still_has_box(plan.arm):
                            self._forget_held(plan.arm)
                    continue
                if self._place_or_replace(slot, plan):
                    continue
                self.get_logger().error(
                    f"number {slot.index} slot still not placed after a respawn; skip it and continue"
                )
                if self._hand_still_has_box(plan.arm):
                    self._forget_held(plan.arm)
            # Replenish only after both hands have finished and returned. The spawn
            # command goes out before the drive back, so the box has landed and
            # settled on the stand while the chassis is still on its way.
            if self.resume:
                want_spawn = batch_index + 1 < len(pairs) and self._stand_box_index() is None
            else:
                want_spawn = picked < len(slots)
            spawned = None
            if want_spawn and bool(self.get_parameter("early_spawn").value):
                spawned = self._spawn_box_start(int(self.ready_index) + 1)
            if not self._drive_to_pickup():
                self.get_logger().warn("could not return to the pickup; drive there on the next trip")
                continue
            if want_spawn:
                if spawned is not None:
                    if not self._spawn_box_finish(spawned):
                        return
                elif not self._spawn_box(int(self.ready_index) + 1):
                    return
        self.get_logger().info("reachable slots are already stacked.")

    def _run_navigation(self):
        """Drive the dual-carry tour. Arms and suction stay where they are."""
        count = int(self.get_parameter("max_boxes").value)
        if count <= 0:
            count = 18
        dwell = float(self.get_parameter("navigate_dwell").value)
        execute = bool(self.get_parameter("execute").value)
        station = pick_plan("left").base
        self.get_logger().info(f"plan {count} place poses on the chassis route, nose kept at the pickup heading")
        try:
            trips = nav_trips(count)
        except NoBasePose as error:
            self.get_logger().error(str(error))
            return
        pairs = sum(1 for trip in trips if len(trip) == 2)
        singles = sum(1 for trip in trips if len(trip) == 1)
        self.get_logger().info(
            f"{len(trips)} trip:{pairs} two-box trips,{singles} one-box trips."
            f"each trip starts at the pickup ({station[0]:.2f}, {station[1]:.2f}) and returns after placing."
        )
        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses.append(self._path_pose(station))
        cursor = station

        def _extend(goal):
            nonlocal cursor
            points = drive_leg(cursor, goal)
            for point in points:
                path.poses.append(self._path_pose(point))
            metres = sum(
                math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip((cursor, *points), points)
            )
            cursor = goal
            return metres

        for trip in trips:
            names = []
            for slot, pose in trip:
                metres = _extend(pose)
                names.append(
                    f"layer{slot.layer + 1}({slot.x:.2f},{slot.y:.2f}) stop({pose[0]:.2f},{pose[1]:.2f}) {metres:.2f} m"
                )
            back = _extend(station)
            self.get_logger().info(",".join(names) + f",return to pickup {back:.2f} m")
        publisher = self.create_publisher(Path, "stack_nav_path", 10)
        publisher.publish(path)
        if not execute:
            self.get_logger().info("execute:=false, publishing the route only; the chassis stays still")
            self.sleep(0.3)
            publisher.publish(path)
            return
        if not self._wait_base(8.0):
            self.get_logger().error("did not receive ground_truth_odom. keep the simulator Play.")
            return
        self.get_logger().info("navigation started. the arm and cup do not move.")
        if not self._drive_leg(station):
            return
        for trip_index, trip in enumerate(trips, start=1):
            for slot, pose in trip:
                self.get_logger().info(
                    f"number {trip_index} trip driving to layer {slot.layer + 1} ({slot.x:.2f}, {slot.y:.2f})"
                )
                if not self._drive_leg(pose):
                    return
                self.get_logger().info(
                    f"arrived at layer {slot.layer + 1} ({slot.x:.2f}, {slot.y:.2f}),chassis stopped, arm still"
                )
                self.sleep(dwell)
            self.get_logger().info(f"number {trip_index} trip placed, returning to the pickup")
            if not self._drive_leg(station):
                return
        self._stop_wheels()
        self.get_logger().info("navigation finished, back at the pickup.")

    def _path_pose(self, point):
        pose = PoseStamped()
        pose.header.frame_id = "world"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(point[0])
        pose.pose.position.y = float(point[1])
        pose.pose.orientation.z = math.sin(float(point[2]) / 2.0)
        pose.pose.orientation.w = math.cos(float(point[2]) / 2.0)
        return pose

    def _drive_leg(self, goal):
        if self.base_pose is None:
            return False
        try:
            points = drive_leg(self.base_pose, goal)
        except NoBasePose as error:
            self._stop_wheels()
            self.get_logger().error(str(error))
            return False
        last = len(points) - 1
        for index, point in enumerate(points):
            if index == last:
                ok = self._drive_straight(*point, pos_tol=0.06, yaw_tol=0.08)
            else:
                ok = self._drive_straight(*point, pos_tol=0.04, yaw_tol=0.06)
            if not ok:
                return False
        return True

    def _hand_still_has_box(self, arm_name):
        arm = self._arms[arm_name]
        if not arm.holding:
            return False
        return self._carry_intact(arm)

    def _forget_held(self, arm_name):
        """Drop the planning attachment after the cup has already lost the box."""
        saved = self.side
        self._use(arm_name)
        self.set_suction(False)
        arm = self._arm()
        if arm.holding or arm.box_index is not None:
            remove = CollisionObject()
            remove.id = arm.carried
            remove.operation = CollisionObject.REMOVE
            attached = AttachedCollisionObject()
            attached.link_name = arm.tool
            attached.object = remove
            scene = PlanningScene()
            scene.is_diff = True
            scene.world.collision_objects = [remove]
            scene.robot_state.attached_collision_objects = [attached]
            scene.robot_state.is_diff = True
            self._call_scene(scene)
        arm.holding = False
        arm.box_index = None
        arm.grip_bad = None
        arm.grip_warn = None
        self._use(saved)

    def _replenish_at_pickup(self):
        """Drive back to the pickup and spawn the next box when the stand is empty."""
        self._stop_wheels()
        if self.base_pose is None or not self._drive_to_pickup():
            self.get_logger().error("could not return to the pickup; skipping this slot")
            return False
        self.pickup_anchor = tuple(self.base_pose)
        if self._stand_box_index() is not None:
            self.get_logger().info("a box is still at the pickup; continue with it")
            return True
        nxt = int(self.ready_index) + 1
        self.get_logger().info(f"spawn at the initial pose box_{nxt},the task continues")
        return self._spawn_box(nxt)

    def _pick_or_replace(self, slot, plan):
        """Pick this slot. A miss spawns a new box at the pickup and tries again."""
        for attempt in range(3):
            if attempt:
                self._forget_held(plan.arm)
            if self._pick_from_stand(plan.arm):
                return True
            self.get_logger().warn(
                f"number {slot.index} slot was not picked, attempt {attempt + 1} ."
                "return to the pickup, spawn a new box, and continue"
            )
            self._forget_held(plan.arm)
            if not self._replenish_at_pickup():
                return False
        return False

    def _place_or_replace(self, slot, plan):
        """Place the held box. A dropped box is replaced at the pickup and tried once more."""
        if self._place_held(slot, plan):
            return True
        for name, arm in self._arms.items():
            if arm.holding and not self._hand_still_has_box(name):
                self.get_logger().warn(
                    f"{'left hand' if name == 'left' else 'right hand'}box was dropped; do not stop, respawn one at the pickup"
                )
                self._forget_held(name)
        if self._hand_still_has_box(plan.arm):
            return self._place_held(slot, plan)
        self.get_logger().warn(f"number {slot.index} slot has no box in hand, spawn another box at the initial pose and place it")
        if not self._replenish_at_pickup():
            return False
        if not self._pick_from_stand(plan.arm):
            self._forget_held(plan.arm)
            return False
        return self._place_held(slot, plan)

    def _poses_fresh(self):
        return (self.box_pose_time is not None
                and (self.get_clock().now()-self.box_pose_time).nanoseconds < 1e9)

    def _wait_station_clear(self, timeout=5.0):
        deadline = self.get_clock().now()+Duration(seconds=timeout)
        reason = "missing the measured box pose"
        while rclpy.ok() and self.get_clock().now() < deadline:
            self.sleep(.1)
            if not self._poses_fresh():
                continue
            blockers = []
            for index, pose in self.box_poses.items():
                if index < 0:
                    continue
                try:
                    if overlaps_station(pose, pickup_center(), BOX):
                        blockers.append(index)
                except ValueError:
                    blockers.append(index)
            if not blockers:
                return True
            reason = f"box_{blockers} still occupies the spawn volume of the new box"
        self.get_logger().error(f"the pickup area is not clear; not spawning:{reason}")
        return False

    def _remember_preplaced(self, count, timeout=15.0):
        """Treat boxes already sitting on the pallet as placed supports."""
        deadline = self.get_clock().now() + Duration(seconds=timeout)
        missing = range(count)
        while rclpy.ok() and self.get_clock().now() < deadline:
            self.sleep(0.1)
            if not self._poses_fresh():
                continue
            missing = [index for index in range(count) if index not in self.box_poses]
            if not missing:
                break
        if missing:
            self.get_logger().error(
                f"the boxes below were not all reported, missing box_{missing[:8]}{'...' if len(missing) > 8 else ''}"
            )
            return False
        for index in range(count):
            pose = self.box_poses[index]
            self.world_boxes.append((f"placed_{index}", pose[:3], BOX))
        self.get_logger().info(f"recorded {count} boxes, treated as support for the layers below")
        return True

    def _filled_from_scene(self, slots):
        """Slots that already have a box, matched from the live poses."""
        deadline = self.get_clock().now() + Duration(seconds=5.0)
        while rclpy.ok() and self.get_clock().now() < deadline and not self._poses_fresh():
            self.sleep(0.1)
        if not self._poses_fresh():
            self.get_logger().error("no fresh box pose, cannot resume from the scene")
            return None
        occupied = {}
        self._placed_box_indexes = set()
        for index, pose in self.box_poses.items():
            if index < 0:
                continue
            best = None
            for slot in slots:
                dist = math.hypot(pose[0] - slot.x, pose[1] - slot.y)
                height = abs(pose[2] - slot.z)
                # Same column repeats every layer. Height keeps a finished
                # layer from marking the boxes still to be stacked above it.
                if dist < 0.12 and height < 0.04 and (best is None or dist < best[0]):
                    best = (dist, slot)
            if best is None:
                continue
            slot = best[1]
            occupied[slot.index] = (index, pose)
            self._placed_box_indexes.add(index)
            self.world_boxes.append((f"placed_{index}", pose[:3], BOX))
        return set(occupied)

    def _stand_box_index(self):
        station = pickup_center()
        for index, pose in self.box_poses.items():
            if index < 0 or pose[2] > 0.55:
                continue
            if any(arm.holding and arm.box_index == index for arm in self._arms.values()):
                continue
            try:
                on_stand = overlaps_station(pose, station, BOX)
            except ValueError:
                continue
            if on_stand:
                return index
        return None

    def _adopt_held_box(self):
        """Keep planning the box that is already on a cup."""
        placed = getattr(self, "_placed_box_indexes", set())
        # Boxes already sitting on a lower layer are above 0.50 m once the
        # stack is a few layers high. They are supports, not a box on a cup.
        supported = set()
        for index, pose in self.box_poses.items():
            if index < 0:
                continue
            for slot in pallet_slots(0.40):
                if (math.hypot(pose[0] - slot.x, pose[1] - slot.y) < 0.12
                        and abs(pose[2] - slot.z) < 0.04):
                    supported.add(index)
                    break
        airborne = [
            (index, pose)
            for index, pose in self.box_poses.items()
            if index >= 0 and index not in placed and index not in supported and pose[2] > 0.50
        ]
        if not airborne:
            self.get_logger().info("no box in hand, start from the next box on the stand")
            return True
        if len(airborne) > 1:
            self.get_logger().error(f"airborne boxes {len(airborne)} boxes, cannot tell which one to resume")
            return False
        index, pose = airborne[0]
        gripping = [name for name, arm in self._arms.items() if arm.grip]
        if len(gripping) != 1:
            self.get_logger().error(
                f"box_{index} is still in the air, but the cup state is {gripping or 'neither is closed'},cannot resume"
            )
            return False
        arm_name = gripping[0]
        self._use(arm_name)
        self._arms[arm_name].box_index = index
        if not self._attach_carried(remove_pickup=False):
            return False
        self.get_logger().info(
            f"{'left hand' if arm_name == 'left' else 'right hand'}still holding box_{index},"
            f"box center ({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.3f}),not grasping again"
        )
        return True

    def _wait_pickup_ready(self, index, timeout=5.0):
        deadline = self.get_clock().now()+Duration(seconds=timeout)
        stable_since = None
        anchor = None
        serial = self.box_pose_serial
        reason = "missing the measured pose of this box"
        while rclpy.ok() and self.get_clock().now() < deadline:
            self.sleep(.05)
            if serial == self.box_pose_serial or not self._poses_fresh():
                continue
            serial = self.box_pose_serial
            pose = self.box_poses.get(index)
            if pose is None:
                continue
            try:
                tilt,yaw = pose_angles(pose)
                valid = pickup_pose_ok(pose,pickup_center(),BOX)
            except ValueError as error:
                reason = str(error)
                stable_since = anchor = None
                continue
            reason = (f"box_{index} tilt {math.degrees(tilt):.1f}°,"
                      f"yaw {math.degrees(yaw):.1f}°,box center {pose[:3]}")
            if not valid:
                stable_since = anchor = None
                continue
            if anchor is None or math.dist(pose[:3],anchor[:3]) > .003 or orientation_distance(pose,anchor) > math.radians(1):
                anchor = pose
                stable_since = self.get_clock().now()
            elif self.get_clock().now()-stable_since >= Duration(seconds=.5):
                self.get_logger().info(f"box_{index} is settled at the pickup, tilt {math.degrees(tilt):.1f}°")
                return True
        self.get_logger().error(f"the new box has not settled or is tilted, not grasping:{reason}")
        return False

    def _refresh_base_pose(self):
        """Read the chassis pose after the wheels have stopped."""
        deadline = self.get_clock().now() + Duration(seconds=0.3)
        while rclpy.ok() and self.get_clock().now() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.base_pose

    def _held_xy_shift(self):
        """Box center minus the cup, in the base frame."""
        measured = self.box_poses.get(self._arm().box_index)
        tool = self._measured_tool()
        if measured is None or tool is None or not self._poses_fresh():
            return (0.0, 0.0)
        return (measured[0] - tool.position.x, measured[1] - tool.position.y)

    def _idle_allowed(self, carrying, dist, error_yaw, aligned):
        """True when a short blocking job will not disturb the drive.

        Only on a straight stretch, far from the goal, with the wheels already
        pointing the right way. Never while turning or in the final approach.
        """
        return bool(carrying and aligned and dist > 0.5 and abs(error_yaw) < 0.12)

    def _nominal_place_xy(self, slot, park):
        """Slot position in the base frame if the chassis stood exactly on ``park``."""
        dx = slot.x - park[0]
        dy = slot.y - park[1]
        cosine = math.cos(park[2])
        sine = math.sin(park[2])
        return cosine * dx + sine * dy, -sine * dx + cosine * dy

    def _place_prefetcher(self, slot, plan):
        """Job for the drive loop: find the highest lift that can hover over the slot.

        One lift is tried per call, at most once a second, while the chassis is
        still far away. The solve uses kinematics only. Collisions depend on
        where the chassis ends up, so they are left to the real solve on arrival.
        What a collision-free solution needs, a kinematic one needs too, so any
        lift above the one found here cannot work and is not tried again there.
        """
        self._hover_hint = None
        state = {"todo": list(PLACE_HOVER_LIFTS), "last": None, "done": False}

        def work():
            if state["done"] or not state["todo"] or self.base_pose is None:
                return
            now = self.get_clock().now()
            if state["last"] is not None and (now - state["last"]) < Duration(seconds=1.0):
                return
            state["last"] = now
            lift = state["todo"].pop(0)
            park = plan.base
            saved = (self.side, self.waist_yaw, self.waist_pitch)
            try:
                self._use(plan.arm)
                self.waist_yaw, self.waist_pitch = float(plan.waist), 0.0
                hover_z = slot.z + self._arm().box_drop + APPROACH_HEIGHT
                solved = self._solve_arm(
                    slot.x, slot.y, hover_z, fixed_lift=lift,
                    chassis=(float(park[0]), float(park[1]), float(park[2])),
                    avoid_collisions=False, quiet=True,
                )
            finally:
                self.side, self.waist_yaw, self.waist_pitch = saved
            if solved is not None:
                state["done"] = True
                self._hover_hint = {"arm": plan.arm, "lift": lift}
                self.get_logger().info(
                    f"the slot was already solved while driving {slot.index} hover lift {lift:.2f},on arrival, start from this lift stage"
                )
            elif not state["todo"]:
                state["done"] = True

        return work

    def _hover_lift_order(self):
        """Lifts to try for the hover pose, using the hint found while driving once."""
        order = list(PLACE_HOVER_LIFTS)
        hint = getattr(self, "_hover_hint", None)
        self._hover_hint = None
        if hint and hint.get("arm") == self.side and hint.get("lift") in order:
            order = [lift for lift in order if lift <= hint["lift"] + 1e-9]
            self.get_logger().info(f"hover lift only tries {order},higher lift stages were already confirmed unreachable while driving")
        return order

    def _place_target(self, slot, park):
        """Cup pose that puts the box center on the slot from the measured stop.

        The chassis parks within a couple of centimetres of the plan. Aiming
        as if it had stopped on the plan would leave that miss in the stack.
        """
        actual = self._refresh_base_pose()
        if actual is None:
            self.get_logger().error("no measured chassis pose, cannot compute the drop")
            return None
        self._sync_scene()
        world_x, world_y = slot.x, slot.y
        place_z = slot.z + self._arm().box_drop
        support = self._measured_support(slot)
        if support is not None:
            place_z = support[2] + BOX[2] + self._arm().box_drop
            self.get_logger().info(
                f"stack on the measured lower layer, highest box center z={support[2]:.3f},"
                f"the position is still slot ({slot.x:.3f}, {slot.y:.3f})"
            )
        sx, sy = world_x, world_y
        shift = self._held_xy_shift()
        if math.hypot(*shift) > 0.05:
            self.get_logger().warn(
                f"the box is offset from the cup by {shift[0] * 100:.1f}, {shift[1] * 100:.1f} cm,"
                "over 5 cm, the drop point does not follow this offset"
            )
            shift = (0.0, 0.0)
        sx -= shift[0]
        sy -= shift[1]
        miss_x = actual[0] - park[0]
        miss_y = actual[1] - park[1]
        miss_yaw = math.atan2(math.sin(actual[2] - park[2]), math.cos(actual[2] - park[2]))
        self.get_logger().info(
            f"measured at arrival ({actual[0]:.3f}, {actual[1]:.3f}) yaw {actual[2]:.3f},"
            f"off the park pose by {miss_x * 100:.1f}, {miss_y * 100:.1f} cm,"
            f"yaw {math.degrees(miss_yaw):.1f}°"
        )
        self.get_logger().info(
            f"slot ({world_x:.3f}, {world_y:.3f}) recomputed from the measured chassis, "
            f"cup goal ({sx:.3f}, {sy:.3f}, {place_z:.3f})"
        )
        return world_x, world_y, place_z, sx, sy

    def _held_box_aligned(self):
        index = self._arm().box_index
        pose = self.box_poses.get(index)
        if not self._poses_fresh() or pose is None:
            self.get_logger().error(f"box_{index} no fresh pose feedback, not releasing")
            return False
        try:
            tilt,yaw = pose_angles(pose)
        except ValueError:
            return False
        if tilt > math.radians(5):
            self.get_logger().error(
                f"box_{index} tilt {math.degrees(tilt):.1f}°,yaw {math.degrees(yaw):.1f}°,not releasing a tilted box"
            )
            return False
        if yaw > math.radians(5) and not self._straighten_held_box():
            self.get_logger().error(
                f"box_{index} tilt {math.degrees(tilt):.1f}°,yaw {math.degrees(yaw):.1f}°,not releasing a tilted box"
            )
            return False
        return True

    def _hold_carry_heading(self):
        """Keep the cup's world yaw fixed while the chassis turns.

        The arm joints are in the base frame. A chassis yaw of 90 degrees
        otherwise spins the box with them, and the suction joint slips.
        """
        if self.base_pose is None:
            return False
        yaw = self.base_pose[2]
        previous = getattr(self, "_carry_heading_yaw", None)
        if previous is not None and abs(math.atan2(
            math.sin(yaw - previous), math.cos(yaw - previous)
        )) < 0.12:
            return False
        self._stop_wheels()
        saved = self.side
        moved = False
        for name, arm in self._arms.items():
            if not arm.holding:
                continue
            self._use(name)
            tool = self._measured_tool()
            if tool is None:
                continue
            solved = None
            for limit in (0.45, 1.2):
                solved = self._solve_arm(
                    tool.position.x, tool.position.y, tool.position.z,
                    max_joint_delta=limit, fixed_lift=self._lift_now(),
                    prefer=self._current_arm(),
                )
                if solved is not None:
                    break
            if solved is not None and self._follow_arm(solved, 0.9):
                moved = True
            else:
                self.get_logger().warn(
                    f"{'left hand' if name == 'left' else 'right hand'}could not follow the chassis yaw; stopping"
                )
        self._use(saved)
        # A failed correction must stay pending. Marking this yaw done let
        # the chassis keep turning while the box spun on the suction joint.
        if moved:
            self._carry_heading_yaw = yaw
            self._carry_heading_misses = 0
            return True
        misses = getattr(self, "_carry_heading_misses", 0) + 1
        self._carry_heading_misses = misses
        if misses < 3:
            return True
        self._carry_heading_yaw = yaw
        self._carry_heading_misses = 0
        self.get_logger().warn("steer compensation failed repeatedly, keep driving with the current arm")
        return False

    def _straighten_held_box(self):
        """Twist the cup so the carried box's long side matches the pallet."""
        index = self._arm().box_index
        measured = self.box_poses.get(index)
        tool = self._measured_tool()
        if measured is None or tool is None or not self._poses_fresh():
            return False
        try:
            yaw = signed_box_yaw(measured)
        except ValueError:
            return False
        if abs(yaw) <= math.radians(5):
            return True
        self.get_logger().info(f"box yaw {math.degrees(yaw):.1f}°,the cup rotates back toward the pallet")
        solved = self._solve_arm(
            tool.position.x, tool.position.y, tool.position.z,
            max_joint_delta=1.2, fixed_lift=self._lift_now(), prefer=self._current_arm(),
            yaw_bias=yaw,
        )
        if solved is None or not self._follow_arm(solved, 0.25):
            return False
        self.sleep(0.4)
        measured = self.box_poses.get(index)
        if measured is None or not self._poses_fresh():
            return False
        try:
            return abs(signed_box_yaw(measured)) <= math.radians(5)
        except ValueError:
            return False

    def _spawn_box_start(self, index):
        """Publish the spawn command and return at once. None when the station is not clear."""
        if not self._wait_station_clear():
            return None
        message = Int32()
        message.data = int(index)
        self.spawn.publish(message)
        return int(index)

    def _spawn_box_finish(self, index):
        """Wait for a box published by _spawn_box_start to appear and settle on the stand."""
        if not self.wait_ready(index, 8.0):
            self.get_logger().error(f"new box {index} did not appear.")
            return False
        self.world_boxes.append(("pickup", pickup_center(), BOX))
        if not self._sync_scene():
            return False
        return self._wait_pickup_ready(index)

    def _spawn_box(self, index):
        started = self._spawn_box_start(index)
        if started is None:
            return False
        return self._spawn_box_finish(started)

    def _pick_from_stand(self, arm_name):
        plan = pick_plan(arm_name)
        self._use(arm_name)
        self.waist_yaw = float(plan.waist)
        # The two arms share the lift. Dropping it below the height that is
        # already carrying the first box presses that box into the body and
        # the seal lets go as soon as the chassis moves.
        self._lift_floor = (
            self._lift_now()
            if any(arm.holding for name, arm in self._arms.items() if name != arm_name)
            else 0.0
        )
        base = getattr(self, "pickup_anchor", self.pickup_base)
        self._stop_wheels()
        if self.base_pose is None:
            self.get_logger().error("no chassis pose while picking")
            return False
        drift = math.dist(self.base_pose[:2], base[:2])
        yaw_err = abs(math.atan2(math.sin(self.base_pose[2] - base[2]),
                                 math.cos(self.base_pose[2] - base[2])))
        # Arm motion can roll the chassis a few centimetres. Driving back
        # while a cup is holding a box is what this check exists to prevent.
        # A creep this small is absorbed by planning from the measured pose.
        if drift > 0.025 or yaw_err > 0.04:
            if drift <= 0.04 and yaw_err <= 0.06:
                self.get_logger().warn(
                    f"before the pick the chassis drifted {drift * 100:.1f} cm,"
                    "not driving again, pick in place from the current measured pose"
                )
                self.pickup_anchor = tuple(self.base_pose)
            else:
                self.get_logger().error(
                    f"the pickup chassis left the measured park pose: current {self.base_pose},park {base};"
                    "stop, do not drive between the two picks"
                )
                return False
        self.get_logger().info(
            f"{'left hand' if arm_name == 'left' else 'right hand'}pick in place, chassis still, waist 0"
        )
        if not self._wait_pickup_ready(self.ready_index):
            return False
        self._sync_scene()
        px, py = pickup_center()[:2]
        box_top = pickup_box_top()
        pick_z = tool_z_for_pick()
        self._apply_measured_boxes()
        self.pick_prim = None
        self.pick_rest_z = None
        measured = self.box_poses[self.ready_index]
        px, py = measured[0], measured[1]
        pick_z = measured[2] + carried_offset()
        box_top = measured[2] + BOX[2]/2
        self.pick_prim = self.ready_index
        self.pick_rest_z = measured[2]
        self._arm().box_index = self.ready_index
        self.get_logger().info(
            f"pickup box_{self.pick_prim} aligned to the measured box center "
            f"({measured[0]:.3f}, {measured[1]:.3f}, {measured[2]:.3f})"
        )
        self.get_logger().info(
            f"box top {box_top:.3f},tool height after the seal contacts {pick_z:.3f}"
        )
        # Seed the approach from an elbow that can actually sit on the box.
        # The other elbow reaches the hover and then cannot descend.
        self.pick_clearance = True
        self._publish_collision_matrix()
        other_held = any(
            arm.holding for name, arm in self._arms.items() if name != arm_name
        )
        contact_z = box_top + GRIP_POINT + 0.006
        hover_z = contact_z + APPROACH_HEIGHT
        # A fixed 0.22 m lift puts the shoulder above this box. The arm then
        # has no inverse solution for the seal, so use the lift that can reach.
        reserve = lift_for_tool_z(hover_z)
        if other_held and self._lift_now() > reserve + 0.01:
            if not self._match_pick_lift(reserve):
                self.pick_clearance = False
                self._publish_collision_matrix()
                return False
        elif abs(self._lift_now() - reserve) > 0.01:
            self.get_logger().info(
                f"before the pick, set the lift to {reserve:.2f} m so the cup can reach the box"
            )
            if not self._follow_lift(reserve, 0.16):
                self.pick_clearance = False
                self._publish_collision_matrix()
                return False
        goal = self._solve_arm(
            px, py, pick_z, fixed_lift=self._lift_now() if other_held else None
        )
        if goal is None and not other_held:
            goal = self._lean_for_pick(px, py, pick_z)
        self.pick_clearance = False
        self._publish_collision_matrix()
        if goal is not None:
            self._arm().seed = {name: goal[name] for name in self._arm().limits}
            self.get_logger().info("choose an arm pose that can seal on the box before picking")
        # Approach without forcing the virtual grip point into the box. The
        # final contact is controlled by measured clearance, not a 4 mm joint
        # planning gate around the old pressed pose.
        sealed = False
        self.pick_clearance = True
        self._publish_collision_matrix()
        try:
            for attempt in range(3):
                self.set_suction(False)
                # Hover on the same elbow as the seal pose chosen above. A
                # hover on the other branch turns the short descent into a
                # 3 rad swing that knocks the box off the stand.
                hover = None
                if self._arm().seed is not None:
                    hover = self._solve_arm(
                        px, py, hover_z, fixed_lift=reserve, prefer=self._arm().seed,
                        stay=True, quick=True, quiet=True,
                    )
                if hover is None:
                    hover = self._solve_arm(px, py, hover_z, fixed_lift=reserve)
                if hover is None or not self._follow_arm(
                    {name: hover[name] for name in self._arm().limits}, 0.35
                ):
                    if other_held or not self._move_tool_direct(px, py, hover_z, "above the pickup", 0.03, False):
                        self.get_logger().warn(
                            f"lift stays at {self._lift_now():.2f} m, same as the left-hand grasp, not going higher"
                        )
                        continue
                if not self._pick_by_lift(px, py, contact_z):
                    if self._realign_above(px, py, hover_z) and self._pick_by_lift(px, py, contact_z):
                        pass
                    else:
                        self.get_logger().warn(
                            f"no alignment at this height; the lift stays at {self._lift_now():.2f} m, not going higher"
                        )
                        self._wait_pickup_ready(self.ready_index)
                        continue
                if not self._grasp(px,py,contact_z):
                    continue
                if self._box_left_stand(px,py,contact_z):
                    sealed=True
                    break
                self.get_logger().warn("the box has not left the stand, after release, check the real gap again")
                self.set_suction(False)
        finally:
            self.pick_clearance = False
            self._publish_collision_matrix()
        if not sealed:
            return False
        if not self._attach_carried():
            return False
        # Leave the stand vertically first. Diagonal carry-out while the box is
        # still on the bench shears the suction seal; Isaac also tracks 2-3 cm
        # behind the command, so a tight FK gate aborts a valid carry.
        clear_z = pick_z + 0.20
        self.pick_clearance = True
        self._publish_collision_matrix()
        try:
            if not self._move_tool(px, py, clear_z, "lift", carry_tolerance=0.05):
                return False
            measured = self._measured_tool()
            if measured is not None and measured.position.z < pick_z + 0.10:
                self.get_logger().warn("the lift is not high enough; raise one more step")
                if not self._move_tool(px, py, clear_z + 0.06, "lift again", carry_tolerance=0.05):
                    return False
                measured = self._measured_tool()
            carry_z = clear_z
            if measured is not None:
                carry_z = max(carry_z, measured.position.z)
            if not self._tuck_carried(carry_z):
                return False
        finally:
            self.pick_clearance = False
            self._publish_collision_matrix()
        return True

    def _descend_to_seal(self, x, y, z):
        """Come straight down from the hover on the elbow the arm already has.

        An unconstrained solve may pick the other branch; the arm then sweeps
        through the box on its way down and pushes it off the stand.
        """
        solved = self._solve_arm(
            x, y, z, max_joint_delta=1.0, fixed_lift=self._lift_now(),
            prefer=self._current_arm(), stay=True,
        )
        if solved is None:
            self.get_logger().warn("no nearby inverse solution for the straight descent onto the box")
            return False
        return self._follow_arm(solved, 0.35)

    def _lean_for_pick(self, x, y, z):
        """Lean the chest when the upright arm cannot seal from the pickup stop.

        ``pickup_base`` keeps the bumper 20 cm behind the stand. From there an
        upright arm still cannot seal. A forward waist pitch brings the
        shoulder over the box. Only used when no other box is held, because
        the lean also swings the other cup.
        """
        upright = self.waist_pitch
        lift = self._lift_now()
        for pitch in PICK_LEANS:
            self.waist_pitch = pitch
            goal = self._solve_arm(x, y, z, fixed_lift=lift, quiet=True)
            if goal is None:
                continue
            self.get_logger().info(
                f"the upright arm cannot reach the seal from the pickup stop; lean the waist {pitch:.2f} rad"
            )
            if self._follow_lift(lift, 0.16):
                return goal
            self.get_logger().warn("the waist did not lean for the pick")
            break
        self.waist_pitch = upright
        return None

    def _box_left_stand(self, x, y, z):
        """The grip topic can stay true while the box never leaves the stand.

        A 6 cm lift of the prismatic joint is enough to see the prim rise.
        Replanning the arm here has no nearby solution and used to drop a
        real grip. If the lift itself cannot move, keep the grip.
        """
        del x, y, z
        lift = self._lift_now()
        target = min(LIFT_LIMIT, lift + 0.06)
        if target - lift <= 0.015:
            return True
        self.get_logger().info("the lift-only carry check raises the lift 6 cm")
        if not self._follow_lift(target, 0.16):
            return False
        if self.pick_prim is None or self.pick_rest_z is None:
            return False
        self.sleep(0.2)
        for _ in range(6):
            rclpy.spin_once(self, timeout_sec=0.05)
        pose = self.box_poses.get(self.pick_prim)
        if pose is None or not self._poses_fresh():
            return False
        if pose[2] >= self.pick_rest_z + 0.03:
            self.get_logger().info(f"the box has left the stand, center height {pose[2]:.3f}")
            return True
        self.get_logger().warn(
            f"box center is still {pose[2]:.3f},before leaving the stand it was {self.pick_rest_z:.3f}"
        )
        return False

    def _stand_up_after_center(self):
        """Bring the chest upright and the left cup home after a center place.

        The center plan leaves the torso leaned. The next upright box is solved
        on that lean and misses the slot.
        """
        self.waist_pitch = 0.0
        self.waist_yaw = 0.0
        self._use("left")
        if not self._move_torso(min(LIFT_LIMIT, max(0.0, self._lift_now()))):
            self.get_logger().warn("the waist did not return upright after the center place")
        pose = self._measured_tool()
        height = pose.position.z if pose is not None else 0.76
        if self._tuck_carried(max(height, 0.76)):
            return True
        self.get_logger().warn("the left hand did not retract after the center place")
        # The cup is empty, so a collision-checked joint move to the fixed
        # tuck is enough. The chassis must not drive with the arm out.
        tuck = {f"Link{i}_L_joint": angle for i, angle in enumerate(_OUTBOARD_LEFT, 1)}
        if self._arm_at(tuck, 0.03) or self._move_named_joints(tuck):
            self.get_logger().info("the empty left arm moved to the tuck pose with a joint move instead")
            return True
        return False

    def _tuck_carried(self, carry_z):
        """Leave the chest in front, move outboard, then pull the box back.

        A diagonal toward the shoulder sweeps the box through the waist even
        when both endpoint tool poses are reachable.
        """
        sign = 1.0 if self.side == "left" else -1.0
        pose = self._measured_tool()
        if pose is None:
            return False
        if self._arm().holding:
            self._reconfigure_outboard(max(carry_z, pose.position.z))
            pose = self._measured_tool()
            if pose is None:
                return False
        goals = [(.24, sign*.46)]
        if self._arm().holding:
            # First go outboard while the box remains in front of the waist.
            goals.insert(0, (.45, sign*.32))
        # One continuous move along the whole route. Every sample was solved
        # first, so the arm never swings through the waist, and it does not
        # stop at each 4 cm step.
        done = self._move_carry_path(goals, carry_z, "retract", speed=0.8)
        if done is False:
            self.get_logger().error("the box could not be retracted along the outside of the waist")
            return False
        if done is None:
            self.get_logger().warn("the full path has no continuous solution, move once along the waist and once to retract")
            if self._arm().holding:
                if not self._carry_once(0.45, sign * 0.32, carry_z, "move to the side of the waist"):
                    return False
            if not self._carry_once(0.24, sign * 0.46, carry_z, "retract"):
                self.get_logger().error("the box could not be retracted along the outside of the waist")
                return False
        pose = self._measured_tool()
        tuck_x = pose.position.x if pose is not None else 0.24
        tuck_y = pose.position.y if pose is not None else sign * 0.46
        if self._arm().holding and getattr(self, "_defer_travel", False):
            self.get_logger().info("the other hand still has to pick, so the lift stays at this grasp height and is not raised to travel height")
            return True
        travel_z = max(carry_z, 0.76 + self._lift_now())
        if self._arm().holding:
            return self._lift_carried_slowly(tuck_x, tuck_y, travel_z, "travel height")
        return self._move_tool(tuck_x, tuck_y, travel_z, "travel height", carry_tolerance=.035)

    def _film_shortfall(self, slot):
        """Drive the real pick to both parks and stop the cup at the last pose that solves.

        The arm steps from the shoulder toward the empty center. The first step
        with no inverse solution is the end of the shot: the cup stays there
        and the log states the remaining centimetres.
        """
        facing = center_place_plan(0)[1]
        parallel = side_place_plan(0)[1]
        for label, plan in (("facing the pallet", facing), ("parallel to the pallet", parallel)):
            self._use(plan.arm)
            self.waist_yaw = float(plan.waist)
            self.get_logger().info(
                f"{label}:drive to ({plan.base[0]:.3f}, {plan.base[1]:.3f}),"
                f"yaw {plan.base[2]:.2f},waist {plan.waist:.2f}"
            )
            if not self._drive_base(*plan.base):
                return
            self._extend_toward_slot(slot, plan, label)
            self.get_logger().info(f"{label}hold this segment for 8 s, so the gap can be recorded")
            self.sleep(8.0)
        self.get_logger().info("both segments have stopped. the window stays open; the center slot was not placed.")

    def _extend_toward_slot(self, slot, plan, label):
        actual = self._refresh_base_pose()
        if actual is None:
            self.get_logger().error(f"{label} has no chassis pose; the arm stays still")
            return
        self.waist_yaw = float(plan.waist)
        if not self._move_torso(0.0):
            self.get_logger().warn(f"{label}the lift did not return to 0, keep reaching at the current height")
        lift = self._lift_now()
        shoulder = shoulder_world(actual, plan.arm, self.waist_yaw)
        place_z = slot.z + self._arm().box_drop
        reached = None
        for fraction in (0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 1.0):
            x = shoulder[0] + (slot.x - shoulder[0]) * fraction
            y = shoulder[1] + (slot.y - shoulder[1]) * fraction
            solved = self._solve_arm(x, y, place_z, fixed_lift=lift, quick=True)
            if solved is None:
                self.get_logger().info(f"{label}:no inverse solution further ahead; the arm stops here")
                break
            if not self._follow_arm(solved, 0.35):
                self.get_logger().error(f"{label}the arm did not execute this step")
                break
            self._wait_tool(x, y, place_z, 2.5, 0.06)
            pose = self._measured_tool()
            if pose is None:
                break
            reached = (pose.position.x, pose.position.y, pose.position.z)
            gap = math.hypot(reached[0] - slot.x, reached[1] - slot.y)
            self.get_logger().info(
                f"{label}:cup ({reached[0]:.3f}, {reached[1]:.3f}, {reached[2]:.3f}),"
                f"still short of the center by {gap * 100:.1f} cm"
            )
        if reached is None:
            self.get_logger().error(f"{label}:the arm did not extend, so this segment shows no gap")
            return
        gap = math.hypot(reached[0] - slot.x, reached[1] - slot.y)
        self.get_logger().info(f"{label}stopped. Still short of the center slot by {gap * 100:.1f} cm")

    def _stack_slots(self, reach):
        """Slots this run stacks. The 11-box node replaces the 3x3 pattern."""
        return pallet_slots(reach)

    def _preplaced_count(self, preplaced):
        """Boxes the scene already has on the pallet before this run."""
        return preplaced

    def _slot_plan(self, slot):
        """Chassis park for one slot when every slot has its own trip."""
        raise NoBasePose(f"slot {slot.index} has no park in this pattern")

    def _prepare_slot(self, slot):
        """Per-slot place settings: carton yaw, footprint, and turn tolerance.

        The cup keeps a fixed world yaw whatever way the chassis faces
        (``world_down_quaternion``), so a quarter turn of the carton is a
        quarter turn of the cup. A rotated carton is registered with its
        footprint swapped.
        """
        rotated = bool(getattr(slot, "rotated", False))
        self._place_yaw_bias = math.pi / 2.0 if rotated else 0.0
        self._target_box_yaw = math.pi / 2.0 if rotated else 0.0
        self._placed_size = (BOX[1], BOX[0], BOX[2]) if rotated else BOX
        self._park_turn_tolerance = self._turn_tolerance_for(slot)

    def _turn_tolerance_for(self, slot):
        return None

    def _place_held(self, slot, plan):
        self._use(plan.arm)
        self.waist_yaw = self._joint_position("waist_yaw_Link") or 0.0
        self.waist_pitch = self._joint_position("waist_pitch_Link") or 0.0
        self.place_path = []
        park = plan.base
        place_z = slot.z + self._arm().box_drop
        self.get_logger().info(
            f"{'left hand' if plan.arm == 'left' else 'right hand'}drive chassis to "
            f"({park[0]:.3f}, {park[1]:.3f}) waist {self.waist_yaw:.2f},place slot {slot.index}"
        )
        # The upright hover prefetch does not apply to the lean place.
        prefetch = bool(self.get_parameter("prefetch_place").value) and not self.lean_every_slot
        idle = self._place_prefetcher(slot, plan) if prefetch else None
        self._prepare_slot(slot)
        if not self._drive_to(park, idle=idle, turn_tolerance=getattr(self, "_park_turn_tolerance", None)):
            if not self._park_near(self._refresh_base_pose(), park):
                return False
            self.get_logger().warn("the chassis did not stop inside the park window, plan the arm place from the measured chassis pose")
        actual = self._refresh_base_pose()
        if actual is not None:
            parked = math.hypot(actual[0] - slot.x, actual[1] - slot.y)
            planned = math.hypot(park[0] - slot.x, park[1] - slot.y)
            if parked > planned + 0.015:
                self.get_logger().info(
                    f"stopped farther from the slot than the park pose {(parked - planned) * 100:.1f} cm,"
                    "return to the park pose before placing, and do not enter the pallet 10 cm safety zone"
                )
                if not self._drive_to(park, final_tolerance=0.02, final_yaw=0.04):
                    return False
        if not self.ninth:
            self.waist_yaw = float(plan.waist)
            self.waist_pitch = 0.0
        target = self._place_target(slot, park)
        if target is None:
            return False
        world_x, world_y, place_z, sx, sy = target
        self.place_supports = {"stand", "pallet"}
        for name, center, _size in self.world_boxes:
            if not name.startswith("placed_"):
                continue
            if under_slot(slot, center) and center[2] < slot.z - 0.04:
                self.place_supports.add(name)
        self._publish_collision_matrix()
        self.get_logger().info(
            f"slot {slot.index} support {sorted(self.place_supports)},"
            f"place goal ({sx:.3f}, {sy:.3f}, {place_z:.3f})"
        )
        if self.ninth or getattr(self, "_placing_center", False):
            if not self._reach_ninth(sx, sy, place_z):
                return False
            return self._release_center(slot, sx, sy, place_z)
        elif not self._place_with_torso(sx, sy, place_z):
            pose = self._measured_tool()
            horizontal = None if pose is None else math.hypot(pose.position.x - sx, pose.position.y - sy)
            if horizontal is None or horizontal > 0.02:
                self._log_tool("place error is too large", sx, sy, place_z)
                return False
            self._release_overhead = True
            self.get_logger().warn(
                f"the first descent did not reach the slot, the cup is already above {horizontal * 100:.1f} cm in ,"
                f"still high by {(pose.position.z - place_z) * 100:.1f} cm, release now"
            )
        if not getattr(self, "_release_overhead", False) and not self._settle_over(sx, sy, place_z, "place", 0.02):
            self.get_logger().error("the cup is not over the slot and the box is still beside it; not releasing.")
            return False
        released = self._release_when_settled(sx, sy, place_z)
        if released is None:
            return False
        measured = self.box_poses.get(self._arm().box_index)
        if measured is not None and self._poses_fresh():
            settled = (measured[0], measured[1], slot.support_z + BOX[2] / 2.0)
        else:
            settled = (released[0], released[1], slot.support_z + BOX[2] / 2.0)
        if not self._detach_at(slot.index, settled):
            self.get_logger().error("the planning scene after release was not confirmed, stop the retreat.")
            return False
        if not self._retreat(sx, sy, place_z + APPROACH_HEIGHT):
            self.get_logger().error("retreat failed the path or measured-pose check, stop; see the earlier log for the pose.")
            return False
        self.get_logger().info(f"placed slot {slot.index}")
        pose = self._measured_tool()
        if pose is None:
            return False
        # Retract before chassis travel, so the empty cup cannot sweep the
        # next box or the newly placed stack during the return trip.
        return self._tuck_carried(max(pose.position.z, .76))

    def _record_place_waypoint(self):
        arm = self._current_arm()
        pose = self._measured_tool()
        if arm is None or pose is None:
            return
        position = (pose.position.x, pose.position.y, pose.position.z)
        self.place_path.append((arm, self._lift_now(), position))


    def _retreat(self, x, y, z):
        # The place descent moved only the lift, so the way out is the same
        # lift coming back up. The arm joints stay in the pose that was over
        # the slot, which keeps the cup from swinging into the stack.
        pose = self._measured_tool()
        if pose is not None and z - pose.position.z > 0.02:
            self.get_logger().info("retreat raises only the lift, the arm keeps the pose it had when it set the box down")
            target = min(LIFT_LIMIT, max(0.0, self._lift_now() + (z - pose.position.z)))
            if not self._follow_lift(target, 0.22):
                return False
            pose = self._measured_tool()
            if pose is None:
                self.get_logger().error("retreat has no tip feedback, cannot confirm clearance")
                return False
            horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
            if pose.position.z >= z - 0.03 and horizontal <= 0.04:
                self._log_tool("retreat complete", x, y, z)
                return True
            self._log_tool("the lift retreat is not enough; the arm lifts clear", x, y, z)
            return self._move_tool(x, y, z, "retreat")
        # Reuse the measured descent branch instead of asking KDL to rediscover
        # a nearby solution at the deeply folded placement pose. Each segment
        # is still planned against the scene, including the newly placed box.
        if len(self.place_path) >= 2:
            self.get_logger().info("retreat segment by segment along the recorded place pose")
            for arm, lift, position in reversed(self.place_path[:-1]):
                if abs(self._lift_now() - lift) > 0.03:
                    self.get_logger().error("the lift moved during the descent, cannot retreat by reversing the arm alone")
                    return False
                if not self._arm_at(arm, 0.02):
                    if not self._move_named_joints(arm):
                        return False
                if not self._wait_tool(*position, timeout=4.0, tolerance=0.035):
                    # Correct once toward the same recorded configuration. Do
                    # not accept controller success without measured feedback.
                    self._log_tool("retreat missed the recorded point; correcting once", *position)
                    if not self._move_named_joints(arm):
                        return False
                    if not self._wait_tool(*position, timeout=4.0, tolerance=0.035):
                        self._log_tool("retreat missed the recorded point", *position)
                        return False
                self._arm().seed = dict(arm)
            pose = self._measured_tool()
            if pose is None:
                self.get_logger().error("retreat has no tip feedback, cannot confirm clearance")
                return False
            # The hover was accepted with a 3.5 cm tracking tolerance on the
            # way in. Allow the same return error, but keep an independent
            # minimum-height and lateral bound against the intended hover.
            horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
            if pose.position.z < z - 0.035 or horizontal > 0.06:
                self._log_tool("retreat clearance is too small or the lateral offset is too large", x, y, z)
                return False
            self._log_tool("retreat complete", x, y, z)
            return True
        # Never bypass pallet collisions or swing straight to a distant carry
        # posture when a local retreat fails.
        return self._move_tool(x, y, z, "retreat")

    def _move_named_joints(self, joints):
        constraints = Constraints()
        for name, value in joints.items():
            joint = JointConstraint()
            joint.joint_name = name
            joint.position = float(value)
            joint.tolerance_above = 0.01
            joint.tolerance_below = 0.01
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        return self._move(self._arm().group, constraints)

    def _wait_base(self, timeout):
        end = self.get_clock().now() + Duration(seconds=timeout)
        while rclpy.ok() and self.get_clock().now() < end:
            if self.base_pose is not None:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return False

    def _into_base(self, x, y):
        base_x, base_y, yaw = self.base_pose
        dx = x - base_x
        dy = y - base_y
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        return cosine * dx + sine * dy, -sine * dx + cosine * dy

    def _from_base(self, x, y):
        base_x, base_y, yaw = self.base_pose
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        return base_x + cosine * x - sine * y, base_y + sine * x + cosine * y

    def _quat_into_base(self, quat):
        """Box orientation from the stage frame into the chassis-fixed world frame."""
        yaw = 0.0 if self.base_pose is None else self.base_pose[2]
        half = -0.5 * yaw
        cz, sz = math.cos(half), math.sin(half)
        qx, qy, qz, qw = quat
        return (
            cz * qx - sz * qy,
            cz * qy + sz * qx,
            sz * qw + cz * qz,
            cz * qw - sz * qz,
        )

    def _clear_stale_carry(self):
        """Drop carried boxes an interrupted run left attached in MoveIt.

        move_group outlives this node. A run stopped while holding a box
        leaves ``carried_left`` on the cup, and every later pick solution
        then collides with it.
        """
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        for arm in self._arms.values():
            remove = CollisionObject()
            remove.id = arm.carried
            remove.operation = CollisionObject.REMOVE
            attached = AttachedCollisionObject()
            attached.link_name = arm.tool
            attached.object = remove
            scene.robot_state.attached_collision_objects.append(attached)
        if not self._call_scene(scene):
            return False
        cleanup = PlanningScene()
        cleanup.is_diff = True
        for arm in self._arms.values():
            remove = CollisionObject()
            remove.id = arm.carried
            remove.operation = CollisionObject.REMOVE
            cleanup.world.collision_objects.append(remove)
        return self._call_scene(cleanup)

    def _sync_scene(self):
        self._apply_measured_boxes()
        objects = []
        self.scene_ids = []
        for name, center, size in self.world_boxes:
            local_x, local_y = center[0], center[1]
            quat = (0.0, 0.0, 0.0, 1.0)
            box_size = size
            if name.startswith("placed_"):
                measured = self.box_poses.get(int(name.split("_", 1)[1]))
                if measured is not None and len(measured) >= 7:
                    quat = tuple(measured[3:7])
                # A settled box can lean a little. The extra margin is what the
                # arm plans around, instead of the ideal slot.
                box_size = (size[0] + 0.02, size[1] + 0.02, size[2])
            objects.append(self._box(name, (local_x, local_y, center[2]), box_size, quat))
            self.scene_ids.append(name)
        return self._apply_scene(objects)

    def _measured_steer(self):
        if self.wheel_state is None:
            return None
        positions = {}
        for name, value in zip(self.wheel_state.name, self.wheel_state.position):
            positions[name] = float(value)
            positions[name.rsplit("/", 1)[-1]] = float(value)
        angles = []
        for steer_name, _, _, _, _ in MODULES:
            if steer_name not in positions:
                return None
            angles.append(positions[steer_name])
        return angles

    def _send_wheels(self, angles, drives):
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

    def _stop_wheels(self):
        for _ in range(5):
            self._send_wheels(self.steer_hold, [0.0, 0.0, 0.0, 0.0])
            self.sleep(0.05)

    def _carry_intact(self, arm):
        """True while the carried box is still up. One false grip sample is not a drop.

        The holding topic can flicker while the chassis yaws. Stop only when
        the prim has actually fallen, or the cup stays open and the pose is gone.
        """
        now = self.get_clock().now()
        fresh = arm.grip_time is not None and (now - arm.grip_time).nanoseconds < 2.0e9
        pose = None if arm.box_index is None else self.box_poses.get(arm.box_index)
        # A box still above the stand has not fallen. A stale grip sample during
        # the first metres of driving is not a drop; z = 0.05 is.
        airborne = pose is not None and pose[2] > 0.55
        if arm.grip is True and fresh:
            arm.grip_bad = None
            return True
        if airborne:
            if getattr(arm, "grip_warn", None) is None:
                arm.grip_warn = now
                self.get_logger().warn(
                    f"{arm.name} suction topic stopped; box center is still {pose[2]:.3f},keep driving"
                )
            return True
        if getattr(arm, "grip_bad", None) is None:
            arm.grip_bad = now
        if (now - arm.grip_bad).nanoseconds < 0.4e9:
            return True
        height = "no box center" if pose is None else f"box center {pose[2]:.3f}"
        reason = "feedback timed out" if not fresh else "the cup has released"
        self.get_logger().error(f"{arm.name} {reason},{height}.this one is discarded; the task does not stop")
        return False

    def _drive_base(self, x, y, yaw, idle=None, final_tolerance=0.06, final_yaw=0.08):
        """Holonomic drive. A straight line that crosses the pallet goes around it."""
        if self.base_pose is None:
            self.sleep(0.2)
        if self.base_pose is None:
            self.get_logger().error("no chassis pose, cannot drive there")
            return False
        goal = (float(x), float(y), float(yaw))
        # Stop inside the window the arm already plans from. Creeping to 1.8 cm
        # is what makes the chassis shuttle around the park.
        if math.dist(self.base_pose[:2],goal[:2]) <= final_tolerance and abs(math.atan2(
            math.sin(self.base_pose[2]-yaw), math.cos(self.base_pose[2]-yaw))) <= final_yaw:
            self._stop_wheels()
            return True
        try:
            points = route_around(self.base_pose, goal)
        except NoBasePose as error:
            self._stop_wheels()
            self.get_logger().error(str(error))
            return False
        if len(points) > 1:
            self.get_logger().info(f"chassis routes around the pallet via {len(points) - 1} corners")
        # Route search is CPU work; consume queued sensor samples before
        # evaluating holding freshness at the first drive step.
        self.sleep(.1)
        last = len(points) - 1
        for index, point in enumerate(points):
            # The last point only has to land inside the arm's correction
            # window. The cup target is recomputed from the measured stop.
            if index == last:
                ok = self._drive_straight(*point, pos_tol=final_tolerance, yaw_tol=final_yaw, idle=idle)
            else:
                ok = self._drive_straight(*point, pos_tol=0.04, yaw_tol=0.06, idle=idle)
            if not ok:
                return False
        return True

    def _drive_to(self, pose, idle=None, final_tolerance=0.06, final_yaw=0.08, turn_at=None, turn_tolerance=None):
        """Drive to a park or the pickup with the policy this run uses."""
        if not self.face_cells:
            return self._drive_base(*pose, idle=idle, final_tolerance=final_tolerance, final_yaw=final_yaw)
        return self._translate_then_turn(pose, idle, final_tolerance, final_yaw, turn_at, turn_tolerance)

    def _translate_then_turn(self, pose, idle=None, final_tolerance=0.06, final_yaw=0.08, turn_at=None, turn_tolerance=None):
        """Translate on the shortest pallet-avoiding route, then turn in place.

        The heading the chassis already has is held for the whole route, so
        nothing swings while it passes the pallet and the stand. At the turn
        point it turns on the spot to ``pose``'s heading. With ``turn_at`` the
        turn happens there and the chassis then translates straight to
        ``pose``. The arm and the cup are not commanded during any of this.
        """
        if self.base_pose is None:
            self.sleep(0.2)
        if self.base_pose is None:
            self.get_logger().error("no chassis pose, cannot drive there")
            return False
        x, y, yaw = (float(v) for v in pose)
        stop = (float(turn_at[0]), float(turn_at[1])) if turn_at is not None else (x, y)
        hold = self.base_pose[2]
        stop_tolerance = final_tolerance if turn_at is None else 0.04
        if turn_tolerance is not None:
            stop_tolerance = min(stop_tolerance, turn_tolerance)
        if math.dist(self.base_pose[:2], stop) > stop_tolerance:
            try:
                points = route_around(self.base_pose, (stop[0], stop[1], hold))
            except NoBasePose as error:
                self._stop_wheels()
                self.get_logger().error(str(error))
                return False
            self.get_logger().info(
                f"translate to ({stop[0]:.3f}, {stop[1]:.3f}) holding heading {math.degrees(hold):.0f}°"
                + (f" via {len(points) - 1} corners" if len(points) > 1 else "")
            )
            self.sleep(0.1)
            last = len(points) - 1
            for index, point in enumerate(points):
                tolerance = stop_tolerance if index == last else 0.04
                if not self._drive_straight(point[0], point[1], hold, pos_tol=tolerance, yaw_tol=0.06, idle=idle):
                    return False
        turn = math.atan2(math.sin(yaw - self.base_pose[2]), math.cos(yaw - self.base_pose[2]))
        if abs(turn) > final_yaw:
            here = self._refresh_base_pose() or self.base_pose
            self.get_logger().info(
                f"turn in place at ({here[0]:.3f}, {here[1]:.3f}) by {math.degrees(turn):.0f}° to face {math.degrees(yaw):.0f}°"
            )
            if not self._drive_straight(here[0], here[1], yaw, pos_tol=0.03, yaw_tol=final_yaw, idle=idle):
                return False
        if turn_at is not None or math.dist(self.base_pose[:2], (x, y)) > final_tolerance:
            if not self._drive_straight(x, y, yaw, pos_tol=final_tolerance, yaw_tol=final_yaw, idle=idle):
                return False
        return True

    def _drive_to_pickup(self):
        """Back to the stand: translate, then turn to face the box."""
        if not self.face_cells:
            return self._drive_to(self.pickup_base)
        # The pick is tuned from the exact stop. A 4.4 cm short stop needed a
        # 0.35 rad lean and the straight descent then had no nearby solution.
        return self._drive_to(
            self.pickup_base,
            turn_at=getattr(self, "pickup_turn_at", None),
            final_tolerance=0.015,
            final_yaw=0.03,
        )

    def _steer_gap_text(self, measured, angles):
        if measured is None:
            return "(no steer feedback)"
        gaps = ", ".join(
            f"{math.degrees(steer_error(current, target)):.0f}°"
            for current, target in zip(measured, angles)
        )
        return f"({gaps})"

    def _park_near(self, actual, park, pos=0.08, yaw=0.10):
        """True when the chassis is close enough to plan the place from here.

        The 1.8 cm park window is what the wrist was tuned for. A stop a few
        centimetres outside it still has a measured pose, and the cup target
        is recomputed from that pose. Farther than this, the shoulder has
        left the cup-down window, so the arm is not asked to try.
        """
        if actual is None:
            return False
        dist = math.hypot(actual[0] - park[0], actual[1] - park[1])
        error = abs(math.atan2(math.sin(actual[2] - park[2]), math.cos(actual[2] - park[2])))
        return dist <= pos and error <= yaw

    # def _drive_straight(self, x, y, yaw, pos_tol=0.04, yaw_tol=0.06):
        # A carried box yaws at about 0.08 rad/s once the wheels finish aligning.
        # The old fixed 45 s budget was spent on that spin, so the chassis was
        # still 5 cm short when the deadline cancelled the final creep.
        deadline = None
        settled = 0
        hold = list(self.steer_hold)
        last_report = self.get_clock().now()
        scene_tick = 0
        park_heading = None
        steer_blocked_since = None
        steer_pause_s = 0.0
        while rclpy.ok() and (deadline is None or self.get_clock().now() < deadline):
            for arm in self._arms.values():
                if arm.holding and not self._carry_intact(arm):
                    self._stop_wheels()
                    return False
            if self.base_pose is None:
                self.sleep(0.05)
                continue
            if deadline is None:
                base_x, base_y, base_yaw = self.base_pose
                yaw_error = abs(math.atan2(math.sin(yaw - base_yaw), math.cos(yaw - base_yaw)))
                distance = math.hypot(x - base_x, y - base_y)
                carrying_now = any(arm.holding for arm in self._arms.values())
                yaw_rate = 0.08 if carrying_now else 0.35
                cruise = 0.12 if carrying_now else 0.35
                cap = 180.0 if carrying_now else 100.0
                budget = min(cap, max(45.0, 20.0 + yaw_error / yaw_rate + distance / cruise))
                deadline = self.get_clock().now() + Duration(seconds=budget)
            base_x, base_y, base_yaw = self.base_pose
            error_x = x - base_x
            error_y = y - base_y
            error_yaw = math.atan2(math.sin(yaw - base_yaw), math.cos(yaw - base_yaw))
            dist = math.hypot(error_x, error_y)
            if dist < pos_tol and abs(error_yaw) < yaw_tol:
                settled += 1
                self._send_wheels(hold, [0.0, 0.0, 0.0, 0.0])
                if settled >= 5:
                    self._stop_wheels()
                    self.get_logger().info(
                        f"chassis at ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                        f"goal ({x:.3f}, {y:.3f})"
                    )
                    return True
                self.sleep(0.05)
                continue
            settled = 0
            cosine = math.cos(base_yaw)
            sine = math.sin(base_yaw)
            forward = cosine * error_x + sine * error_y
            lateral = -sine * error_x + cosine * error_y
            # Spin to the waypoint heading before rolling. Turning while
            # translating moves the steer target every cycle, the alignment
            # gate then cuts the drive, and the chassis crawls at ~0.15 m/s.
            carrying = any(arm.holding for arm in self._arms.values())
            if carrying:
                paused = self.get_clock().now()
                if self._hold_carry_heading():
                    if deadline is not None:
                        deadline = deadline + (self.get_clock().now() - paused)
                    continue
            # A 0.9 rad/s spin yaws the cup faster than the box can follow.
            # The suction constraint breaks at 15 degrees and the box drops.
            turn_cap = 0.20 if carrying else 0.9
            # Inside 12 cm, a few degrees of leftover yaw makes the last
            # step a strafe. The steer angles jump, and driving before they
            # arrive cancels out, so the chassis sits still.
            if abs(error_yaw) > 0.12 or (dist < 0.12 and abs(error_yaw) > yaw_tol):
                park_heading = None
                forward = 0.0
                lateral = 0.0
                turn = max(-turn_cap, min(turn_cap, (0.6 if carrying else 1.8) * error_yaw))
            elif dist > pos_tol:
                turn = 0.0
                speed = math.hypot(forward, lateral)
                limit = (0.22 if carrying else 0.55) if dist > 0.25 else 0.08
                if speed > limit and speed > 1.0e-6:
                    forward *= limit / speed
                    lateral *= limit / speed
                elif dist < 0.15 and 1.0e-6 < speed < 0.10:
                    # The raw command equals the remaining distance. At about
                    # 5 cm/s the wheels stop against stiction and the chassis
                    # sits 5 cm short until the travel budget runs out.
                    forward *= 0.10 / speed
                    lateral *= 0.10 / speed
                # Keep one steer solution through the straight approach.
                # Refreshing it every cycle flips a tire by 180 degrees and the
                # alignment gate then zeroes the drive, so the chassis stalls
                # about 5 cm short of the park.
                speed = math.hypot(forward, lateral)
                heading = math.atan2(lateral, forward)
                # Inside 10 cm the remaining-error direction jitters by more
                # than the 0.40 rad latch. Each jump turns one tire around,
                # the alignment gate holds the drive at zero, and the chassis
                # sits about 5 cm short until the travel budget runs out.
                if park_heading is None:
                    park_heading = heading
                else:
                    delta = abs(math.atan2(
                        math.sin(heading - park_heading), math.cos(heading - park_heading)
                    ))
                    along = (
                        forward * math.cos(park_heading) + lateral * math.sin(park_heading)
                    )
                    if dist < 0.10 and along < 0.0:
                        park_heading = heading
                    elif delta < 0.40 or dist < 0.10:
                        forward = speed * math.cos(park_heading)
                        lateral = speed * math.sin(park_heading)
                    else:
                        park_heading = heading
            else:
                park_heading = None
                forward = 0.0
                lateral = 0.0
                turn = 0.0 if abs(error_yaw) < yaw_tol else max(-turn_cap, min(turn_cap, (0.6 if carrying else 1.4) * error_yaw))
            # Keep the steer target chosen for this twist. Re-seeding it from
            # the measured angle every cycle flips a wheel between the two
            # equivalent headings, so the drive speed stays at zero.
            measured = self._measured_steer()
            angles, drives = twist_to_wheels(forward, lateral, turn, hold)
            hold = angles
            self.steer_hold = angles
            aligned = measured is not None and all(
                steer_error(current, target) <= 0.12 for current, target in zip(measured, angles)
            )
            now = self.get_clock().now()
            if not aligned:
                drives = [0.0, 0.0, 0.0, 0.0]
                # Steering is not travel. The 45 s budget used to expire while
                # the tires were still turning, with the chassis 5 cm short.
                if steer_blocked_since is None:
                    steer_blocked_since = now
                elif (now - steer_blocked_since).nanoseconds > 8.0e9:
                    park_heading = None
                    steer_blocked_since = now
                    self.get_logger().warn(
                        "steer wheels did not align within 8 s; relocking the travel direction."
                        + self._steer_gap_text(measured, angles)
                    )
                if deadline is not None and steer_pause_s < 30.0:
                    deadline = deadline + Duration(seconds=0.05)
                    steer_pause_s += 0.05
            else:
                steer_blocked_since = None
            if (now - last_report).nanoseconds > 5.0e9:
                last_report = now
                gap = "" if aligned else ",steer is not aligned yet" + self._steer_gap_text(measured, angles)
                self.get_logger().info(
                    f"chassis ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                    f"from the goal {dist:.3f} m{gap}"
                )
            scene_tick += 1
            if scene_tick >= 10 and not self.navigate_only:
                scene_tick = 0
                self._sync_scene()
            self._send_wheels(angles, drives)
            self.sleep(0.05)
        self._stop_wheels()
        if self.base_pose is None:
            self.get_logger().error(f"chassis did not reach ({x:.3f}, {y:.3f}),no odometry")
        else:
            base_x, base_y, base_yaw = self.base_pose
            self.get_logger().error(
                f"chassis did not reach ({x:.3f}, {y:.3f}),stopped at ({base_x:.3f}, {base_y:.3f}) "
                f"yaw {base_yaw:.3f}"
            )
        return False
    def _drive_straight(self, x, y, yaw, pos_tol=0.04, yaw_tol=0.06, idle=None):
        # A carried box yaws at about 0.08 rad/s once the wheels finish aligning.
        # The old fixed 45 s budget was spent on that spin, so the chassis was
        # still 5 cm short when the deadline cancelled the final creep.
        deadline = None
        settled = 0
        hold = list(self.steer_hold)
        last_report = self.get_clock().now()
        scene_tick = 0
        park_heading = None
        steer_blocked_since = None
        steer_pause_s = 0.0
        still_pose = None
        still_since = None
        while rclpy.ok() and (deadline is None or self.get_clock().now() < deadline):
            for arm in self._arms.values():
                if arm.holding and not self._carry_intact(arm):
                    self._stop_wheels()
                    return False
            if self.base_pose is None:
                self.sleep(0.05)
                continue
            if deadline is None:
                base_x, base_y, base_yaw = self.base_pose
                yaw_error = abs(math.atan2(math.sin(yaw - base_yaw), math.cos(yaw - base_yaw)))
                distance = math.hypot(x - base_x, y - base_y)
                carrying_now = any(arm.holding for arm in self._arms.values())
                yaw_rate = 0.15 if carrying_now else 0.35
                cruise = 0.12 if carrying_now else 0.35
                cap = 180.0 if carrying_now else 100.0
                budget = min(cap, max(45.0, 20.0 + yaw_error / yaw_rate + distance / cruise))
                deadline = self.get_clock().now() + Duration(seconds=budget)
            base_x, base_y, base_yaw = self.base_pose
            error_x = x - base_x
            error_y = y - base_y
            error_yaw = math.atan2(math.sin(yaw - base_yaw), math.cos(yaw - base_yaw))
            dist = math.hypot(error_x, error_y)
            if dist < pos_tol and abs(error_yaw) < yaw_tol:
                settled += 1
                self._send_wheels(hold, [0.0, 0.0, 0.0, 0.0])
                if settled >= 5:
                    self._stop_wheels()
                    self.get_logger().info(
                        f"chassis at ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                        f"goal ({x:.3f}, {y:.3f})"
                    )
                    return True
                self.sleep(0.05)
                continue
            settled = 0
            if still_pose is None or math.hypot(base_x - still_pose[0], base_y - still_pose[1]) > 0.01:
                still_pose = (base_x, base_y)
                still_since = self.get_clock().now()
            elif (self.get_clock().now() - still_since).nanoseconds > 2.0e9:
                if pos_tol >= 0.05 and dist <= 0.08 and abs(error_yaw) <= 0.10:
                    self._stop_wheels()
                    self.get_logger().info(
                        f"chassis stopped at ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                        f"from the goal {dist * 100:.1f} cm, no more nudging, plan the arm from this pose"
                    )
                    return True
                park_heading = None
                still_since = self.get_clock().now()
                self.get_logger().warn(
                    f"chassis stopped {dist:.3f} m for more than 2 s, relocking the travel direction"
                )
            cosine = math.cos(base_yaw)
            sine = math.sin(base_yaw)
            forward = cosine * error_x + sine * error_y
            lateral = -sine * error_x + cosine * error_y
            carrying = any(arm.holding for arm in self._arms.values())

            # Blocking _hold_carry_heading() was removed.
            # While carrying, keep the arms tucked and finish the turn at a
            # steady rate (turn_cap=0.20). Avoid repeated stops and the wrist
            # hitting the ±1.57 rad limit.

            # A 0.9 rad/s spin yaws the cup faster than the box can follow.
            # The suction constraint breaks at 15 degrees and the box drops.
            turn_cap = 0.20 if carrying else 0.9
            # Inside 12 cm, a few degrees of leftover yaw makes the last
            # step a strafe. Farther out, turn while driving.
            if dist < 0.12 and abs(error_yaw) > yaw_tol:
                park_heading = None
                forward = 0.0
                lateral = 0.0
                turn = max(-turn_cap, min(turn_cap, (0.8 if carrying else 1.8) * error_yaw))
            elif dist > pos_tol:
                turn = 0.0
                if abs(error_yaw) > 0.08:
                    turn = max(-turn_cap, min(turn_cap, (0.6 if carrying else 1.0) * error_yaw))
                speed = math.hypot(forward, lateral)
                limit = (0.70 if carrying else 1.40) if dist > 0.30 else (0.22 if carrying else 0.35)
                if speed > limit and speed > 1.0e-6:
                    forward *= limit / speed
                    lateral *= limit / speed
                elif dist < 0.15 and 1.0e-6 < speed < 0.10:
                    # The raw command equals the remaining distance. At about
                    # 5 cm/s the wheels stop against stiction and the chassis
                    # sits 5 cm short until the travel budget runs out.
                    forward *= 0.10 / speed
                    lateral *= 0.10 / speed
                # Keep one steer solution through the straight approach.
                # Refreshing it every cycle flips a tire by 180 degrees and the
                # alignment gate then zeroes the drive, so the chassis stalls
                # about 5 cm short of the park.
                speed = math.hypot(forward, lateral)
                heading = math.atan2(lateral, forward)
                # Inside 10 cm the remaining-error direction jitters by more
                # than the 0.40 rad latch. Each jump turns one tire around,
                # the alignment gate holds the drive at zero, and the chassis
                # sits about 5 cm short until the travel budget runs out.
                if park_heading is None:
                    park_heading = heading
                else:
                    delta = abs(math.atan2(
                        math.sin(heading - park_heading), math.cos(heading - park_heading)
                    ))
                    along = (
                        forward * math.cos(park_heading) + lateral * math.sin(park_heading)
                    )
                    if dist < 0.10 and along < 0.0:
                        if pos_tol >= 0.05 and dist <= 0.08 and abs(error_yaw) <= 0.10:
                            self._stop_wheels()
                            self.get_logger().info(
                                f"chassis passed the park pose, stopped at ({base_x:.3f}, {base_y:.3f}),"
                                f"from the goal {dist * 100:.1f} cm, not backing up, plan the arm from this pose"
                            )
                            return True
                        park_heading = heading
                    elif delta < 0.40 or dist < 0.10:
                        forward = speed * math.cos(park_heading)
                        lateral = speed * math.sin(park_heading)
                    else:
                        park_heading = heading
            else:
                park_heading = None
                forward = 0.0
                lateral = 0.0
                turn = 0.0 if abs(error_yaw) < yaw_tol else max(-turn_cap, min(turn_cap, (0.8 if carrying else 1.4) * error_yaw))
            # Keep the steer target chosen for this twist. Re-seeding it from
            # the measured angle every cycle flips a wheel between the two
            # equivalent headings, so the drive speed stays at zero.
            measured = self._measured_steer()
            angles, drives = twist_to_wheels(forward, lateral, turn, hold)
            hold = angles
            self.steer_hold = angles
            steer_limit = 0.12 if dist < 0.06 else 0.26
            aligned = measured is not None and all(
                steer_error(current, target) <= steer_limit for current, target in zip(measured, angles)
            )
            now = self.get_clock().now()
            if not aligned:
                drives = [0.0, 0.0, 0.0, 0.0]
                # Steering is not travel. The 45 s budget used to expire while
                # the tires were still turning, with the chassis 5 cm short.
                if steer_blocked_since is None:
                    steer_blocked_since = now
                elif (now - steer_blocked_since).nanoseconds > 8.0e9:
                    park_heading = None
                    steer_blocked_since = now
                    self.get_logger().warn(
                        "steer wheels did not align within 8 s; relocking the travel direction."
                        + self._steer_gap_text(measured, angles)
                    )
                if deadline is not None and steer_pause_s < 30.0:
                    deadline = deadline + Duration(seconds=0.05)
                    steer_pause_s += 0.05
            else:
                steer_blocked_since = None
            if (now - last_report).nanoseconds > 5.0e9:
                last_report = now
                gap = "" if aligned else ",steer is not aligned yet" + self._steer_gap_text(measured, angles)
                self.get_logger().info(
                    f"chassis ({base_x:.3f}, {base_y:.3f}) yaw {base_yaw:.3f},"
                    f"from the goal {dist:.3f} m{gap}"
                )
            scene_tick += 1
            if scene_tick >= 10 and not self.navigate_only:
                scene_tick = 0
                self._sync_scene()
            self._send_wheels(angles, drives)
            # The wheels have just been given a fresh command and keep it while this
            # runs, so a short blocking job here costs a few centimetres of open-loop
            # travel on a straight stretch, not a stop.
            if idle is not None and self._idle_allowed(carrying, dist, error_yaw, aligned):
                idle()
            self.sleep(0.05)
        self._stop_wheels()
        if self.base_pose is None:
            self.get_logger().error(f"chassis did not reach ({x:.3f}, {y:.3f}),no odometry")
        else:
            base_x, base_y, base_yaw = self.base_pose
            self.get_logger().error(
                f"chassis did not reach ({x:.3f}, {y:.3f}),stopped at ({base_x:.3f}, {base_y:.3f}) "
                f"yaw {base_yaw:.3f}"
            )
        return False
        
    def _joint_position(self, name):
        if self.joint_state is None:
            return None
        positions = dict(zip(self.joint_state.name, self.joint_state.position))
        if name not in positions:
            return None
        return float(positions[name])

    def _move_torso(self, lift):
        # A goal that is already satisfied produces an empty trajectory, which
        # MoveIt reports as INVALID_MOTION_PLAN (-2).
        targets = (
            ("linear_Link", lift),
            ("waist_pitch_Link", self.waist_pitch),
            ("waist_yaw_Link", self.waist_yaw),
        )
        already_there = True
        for name, value in targets:
            current = self._joint_position(name)
            if current is None or abs(current - value) >= 0.03:
                already_there = False
                break
        if already_there:
            return True
        constraints = Constraints()
        for name, value in (
            ("linear_Link", lift),
            ("waist_pitch_Link", self.waist_pitch),
            ("waist_yaw_Link", self.waist_yaw),
        ):
            joint = JointConstraint()
            joint.joint_name = name
            joint.position = float(value)
            joint.tolerance_above = 0.02
            joint.tolerance_below = 0.02
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        if self._move("torso", constraints):
            return True
        # An empty trajectory is reported as -2. If the joints are already
        # on the goal, the lift does not need to move.
        if self._torso_matches(targets, 0.05):
            self.get_logger().info(f"lift is already at {lift:.3f},an empty plan counts as arrived")
            return True
        measured = ", ".join(
            f"{name}={self._joint_position(name)}" for name, _value in targets
        )
        self.get_logger().error(f"lift goal {lift:.3f},current {measured}")
        return False

    def _torso_matches(self, targets, tolerance):
        for name, value in targets:
            current = self._joint_position(name)
            if current is None or abs(current - value) >= tolerance:
                return False
        return True

    def _follow_joints(self, client, names, targets, speed, label, finish=True):
        """Straight smooth step in joint space. RRT between tiny goals is what wobbles."""
        if not client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error(f"not connected to {label} trajectory, cannot move smoothly")
            return False
        current = []
        for name in names:
            value = self._joint_position(name)
            if value is None:
                self.get_logger().error(f"{label}missing joint {name}")
                return False
            current.append(value)
        goal_pos = [float(targets[name]) for name in names]
        delta = max(abs(start - end) for start, end in zip(current, goal_pos))
        if delta < 0.004:
            return True
        duration = max(0.35, delta / speed)
        steps = max(6, int(duration / 0.15))
        trajectory = JointTrajectory()
        trajectory.joint_names = list(names)
        for index in range(1, steps + 1):
            fraction = index / steps
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            point = JointTrajectoryPoint()
            point.positions = [
                start + (end - start) * smooth for start, end in zip(current, goal_pos)
            ]
            point.time_from_start.sec = int(duration * fraction)
            point.time_from_start.nanosec = int((duration * fraction % 1.0) * 1e9)
            trajectory.points.append(point)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        self.get_logger().info(f"{label}smooth motion {duration:.1f} s, amplitude {delta:.3f}")
        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label}trajectory was rejected")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None or wrapped.result.error_code != 0:
            code = None if wrapped is None else wrapped.result.error_code
            self.get_logger().error(f"{label}trajectory did not finish, error {code}")
            return False
        # Goal tolerance can report success while a joint is still several
        # degrees short. One short extra move finishes that last bit.
        leftover = 0.0
        for name in names:
            value = self._joint_position(name)
            if value is not None:
                leftover = max(leftover, abs(value - targets[name]))
        if finish and leftover > 0.03:
            return self._follow_joints(client, names, targets, max(speed * 0.5, 0.02), label, False)
        return True

    def _follow_lift(self, lift, speed):
        pitch = self._joint_position("waist_pitch_Link")
        yaw = self._joint_position("waist_yaw_Link")
        # The 9th box leans the chest. Every other lift move keeps the pose it has.
        if abs(self.waist_pitch) > 1e-4:
            pitch = self.waist_pitch
            yaw = self.waist_yaw
        targets = {
            "linear_Link": min(LIFT_LIMIT, max(0.0, float(lift))),
            "waist_pitch_Link": 0.0 if pitch is None else pitch,
            "waist_yaw_Link": 0.0 if yaw is None else yaw,
        }
        return self._follow_joints(
            self.torso_traj,
            ("linear_Link", "waist_pitch_Link", "waist_yaw_Link"),
            targets,
            speed,
            "lift",
        )

    def _follow_arm(self, joints, speed):
        return self._follow_joints(self._arm().trajectory, tuple(self._arm().limits), joints, speed, "arm")

    def _place_with_torso(self, x, y, z):
        """Hover with one smooth arm move, then drop by the lift alone.

        Re-solving the arm every few centimetres is what made the cup wobble
        and release early. The lift axis is base Z, so a fixed arm goes
        straight down.
        """
        hover_z = z + APPROACH_HEIGHT
        solved = None
        lift_hover = None
        # Highest lift that can still reach this slot wins: the descent is then
        # only the prismatic joint. A far column cannot reach while the lift is high.
        for candidate in self._hover_lift_order():
            solved = self._solve_arm(x, y, hover_z, fixed_lift=candidate)
            if solved is not None:
                lift_hover = candidate
                break
        if solved is None:
            for candidate in (0.12, 0.06, 0.0, 0.20):
                solved = self._solve_arm(x, y, z, fixed_lift=candidate)
                if solved is not None:
                    lift_hover = candidate
                    hover_z = z
                    self.get_logger().info("no inverse solution above, move smoothly to the place height")
                    break
        if solved is None:
            self.get_logger().warn("no inverse solution on the lift; place with arm segments instead")
            if not self._move_tool(x, y, z + APPROACH_HEIGHT, "above the place"):
                return False
            return self._move_tool(x, y, z, "place")
        self.get_logger().info(
            f"place rises to {lift_hover:.3f} then lower only the lift, goal height {z:.3f}"
        )
        if not self._follow_lift(lift_hover, 0.22):
            return False
        if not self._follow_arm(solved, 0.8):
            return False
        self._arm().seed = {name: solved[name] for name in self._arm().limits}
        if not self._wait_tool(x, y, hover_z, 3.0, 0.03):
            self._log_tool("above the place", x, y, hover_z)
        pose = self._measured_tool()
        if pose is None:
            return False
        lift_fix = self._lift_now() + (hover_z - pose.position.z)
        lift_fix = min(LIFT_LIMIT, max(0.0, lift_fix))
        if abs(lift_fix - self._lift_now()) > 0.01 and not self._follow_lift(lift_fix, 0.18):
            return False
        pose = self._measured_tool()
        if pose is None:
            return False
        horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
        if horizontal > 0.015:
            self.get_logger().warn(f"after arrival the lateral error is still {horizontal * 100:.1f} cm, the arm nudges once")
            self._aim_arm(x, y, pose.position.z, pose.position.z, correct_bias=True)
            pose = self._measured_tool()
            if pose is None:
                return False
            horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
            if horizontal > 0.02:
                self._log_tool("the error above the place pose is too large", x, y, hover_z)
                return False
        self.place_path = []
        self._record_place_waypoint()
        self.get_logger().info(f"step the lift down to {z:.3f},if offset, pull back before lowering")
        # One long lift move lets a brush against the previous box fold the arm
        # and the cup finishes centimetres high. Short steps stop that early.
        for _ in range(16):
            pose = self._measured_tool()
            if pose is None:
                return False
            horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
            high = pose.position.z - z
            self._log_tool("place", x, y, z)
            if horizontal <= 0.02 and abs(high) <= 0.004:
                self._record_place_waypoint()
                return True
            # Under 2 cm is already inside the release gate. Nudging a
            # fully stretched arm here never closes the last centimetre
            # and blocks the lift drop.
            if horizontal > 0.02:
                aim_z = z if high < 0.025 else pose.position.z
                if not self._aim_arm(x, y, aim_z, pose.position.z, correct_bias=True, speed=0.2):
                    break
                pose = self._measured_tool()
                if pose is None:
                    return False
                moved = math.hypot(pose.position.x - x, pose.position.y - y)
                if moved > horizontal - 0.005:
                    self.get_logger().warn("the arm correction for this step got no closer, not forcing it")
                    break
                continue
            if high <= 0.004:
                break
            # The last 4 cm used to drop in one 6 cm step. The box was still
            # moving when the cup opened, and it slid off the cell.
            step = min(0.02, high) if high < 0.04 else min(0.03, high)
            speed = 0.04 if high < 0.04 else 0.08
            target_lift = self._lift_now() - step
            if target_lift < 0.0:
                if self._lift_now() > 0.008 and not self._follow_lift(0.0, speed):
                    return False
                self.get_logger().info("the lift is at its lowest, the arm smoothly covers the remaining height")
                if not self._aim_arm(x, y, z, pose.position.z, correct_bias=True, speed=0.2):
                    break
                continue
            before_z = pose.position.z
            if not self._follow_lift(max(0.0, target_lift), speed):
                return False
            pose = self._measured_tool()
            if pose is None:
                return False
            dropped = before_z - pose.position.z
            if dropped < 0.5 * step:
                self.get_logger().warn(
                    f"liftlower {step * 100:.1f} cm, the tip only dropped {dropped * 100:.1f} cm, the arm descends instead"
                )
                if not self._aim_arm(x, y, z, pose.position.z, correct_bias=True, speed=0.2):
                    break
        pose = self._measured_tool()
        if pose is None:
            return False
        horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
        high = pose.position.z - z
        if horizontal <= 0.02 and high <= 0.004:
            self._record_place_waypoint()
            return True
        if horizontal <= 0.02:
            self._release_overhead = True
            self.get_logger().warn(
                f"the cup is already directly above the goal, still high by {high * 100:.1f} cm, no more lift motion, release now"
            )
            self._record_place_waypoint()
            return True
        self._log_tool("place error is too large", x, y, z)
        return False

    def _aim_arm(self, x, y, z, fallback_z, correct_bias=False, speed=0.6):
        """Smooth arm correction, optionally compensating measured load bias."""
        lift = self._lift_now()
        solved = self._solve_arm(x,y,z,fixed_lift=lift)
        used_z = z
        if solved is None and abs(z - fallback_z) > 0.015:
            self.get_logger().warn(
                f"a downward wrist cannot reach this height, still short by {abs(z - fallback_z) * 100:.1f} cm, no more back-and-forth nudges"
            )
            return False
        if solved is None and abs(z-fallback_z) > .005:
            used_z = fallback_z
            solved = self._solve_arm(x,y,used_z,fixed_lift=lift)
        if solved is None:
            self.get_logger().warn("no arm inverse solution while setting down")
            return False
        if not self._follow_arm(solved, speed):
            return False
        if correct_bias:
            # Repeating the same IK target does not remove a loaded joint's
            # steady tracking error. Offset the requested pose once, retaining
            # the same elbow and still checking the measured final position.
            pose = self._measured_tool()
            if pose is None:
                return False
            error=(x-pose.position.x,y-pose.position.y,used_z-pose.position.z)
            gap=math.sqrt(sum(v*v for v in error))
            if .012 < gap <= .04:
                adjusted=self._solve_arm(
                    x+error[0],y+error[1],used_z+error[2],.25,
                    fixed_lift=self._lift_now(),prefer=self._current_arm(),
                )
                if adjusted is not None:
                    self.get_logger().info(f"compensate using the measured load offset {gap*100:.1f} cm")
                    return self._follow_arm(adjusted,.25)
        return True

    def _current_arm(self):
        if self.joint_state is None:
            return None
        positions = dict(zip(self.joint_state.name, self.joint_state.position))
        if any(name not in positions for name in self._arm().limits):
            return None
        return {name: float(positions[name]) for name in self._arm().limits}

    def _lift_now(self):
        if self.joint_state is None:
            return 0.0
        positions = dict(zip(self.joint_state.name, self.joint_state.position))
        return float(positions.get("linear_Link", 0.0))

    def _candidate_lifts(self, tool_z):
        preferred = lift_for_tool_z(tool_z)
        lifts = []
        for value in (preferred, self._lift_now(), 0.0, 0.2, 0.4, 0.6):
            value = min(LIFT_LIMIT, max(0.0, float(value)))
            if all(abs(value - other) > 0.03 for other in lifts):
                lifts.append(value)
        return lifts

    def _ik_seed(self, arm, lift):
        names = []
        positions = []
        if self.joint_state is not None:
            names = list(self.joint_state.name)
            positions = [float(value) for value in self.joint_state.position]
        index = {name: i for i, name in enumerate(names)}

        def set_joint(name, value):
            if name in index:
                positions[index[name]] = float(value)
                return
            index[name] = len(names)
            names.append(name)
            positions.append(float(value))

        for name, value in arm.items():
            set_joint(name, value)
        set_joint("linear_Link", lift)
        set_joint("waist_pitch_Link", self.waist_pitch)
        set_joint("waist_yaw_Link", self.waist_yaw)
        state = JointState()
        state.name = names
        state.position = positions
        return state

    def _outboard_seed(self):
        """Joint seed for a downward cup with the elbow on this arm's own side."""
        values = []
        for index, value in enumerate(_OUTBOARD_LEFT):
            if self.side == "right" and (index + 1) in (1, 3, 5, 7):
                value = -value
            values.append(value)
        return dict(zip(self._arm().limits, values))

    def _mirrored_arm_seed(self):
        """This arm's joints copied from the other arm with the mirror signs.

        Joints 1, 3, 5 and 7 flip. Joints 2, 4 and 6 stay, because their axes
        already point the opposite way. The cup-down orientation is unchanged.
        """
        if self.joint_state is None:
            return None
        other = "right" if self.side == "left" else "left"
        positions = dict(zip(self.joint_state.name, self.joint_state.position))
        src = "L" if other == "left" else "R"
        dst = "L" if self.side == "left" else "R"
        mirrored = {}
        for index in range(1, 8):
            name = f"Link{index}_{src}_joint"
            if name not in positions:
                return None
            sign = -1.0 if index in (1, 3, 5, 7) else 1.0
            mirrored[f"Link{index}_{dst}_joint"] = sign * float(positions[name])
        return mirrored

    def _elbow_side_cost(self, solution):
        """Prefer the mirrored outboard elbow. The cup is already required to face down.

        Left: Link1 positive, Link3 negative. Right: the opposite signs.
        """
        sign = 1.0 if self.side == "left" else -1.0
        tag = "L" if self.side == "left" else "R"
        link1 = solution.get(f"Link1_{tag}_joint", 0.0)
        link3 = solution.get(f"Link3_{tag}_joint", 0.0)
        cost = 12.0 * max(0.0, 0.25 - link1 * sign)
        cost += 8.0 * max(0.0, link3 * sign)
        return cost

    def _reconfigure_outboard(self, z):
        """Turn the elbow out while the cup stays down at its current point."""
        pose = self._measured_tool()
        seed = self._outboard_seed()
        if pose is None:
            return True
        if self._elbow_side_cost(self._current_arm() or {}) < 1.0:
            return True
        self.get_logger().info(f"{'left hand' if self.side == 'left' else 'right hand'}the elbow is inside; flip it outward and keep the cup down")
        saved = self._arm().seed
        self._arm().seed = seed
        try:
            solved = self._solve_arm(
                pose.position.x,
                pose.position.y,
                z,
                max_joint_delta=3.0,
                fixed_lift=self._lift_now(),
                prefer=seed,
            )
        finally:
            self._arm().seed = saved
        if solved is None or self._elbow_side_cost(solved) > 2.0:
            self.get_logger().warn("no outward solution for flipping the elbow in place, continue with the current downward pose")
            return True
        followed = self._follow_arm({name: solved[name] for name in self._arm().limits}, 0.25)
        if followed:
            self._arm().seed = {name: solved[name] for name in self._arm().limits}
        return followed

    def _stamp_chassis(self, robot_state, pose=None):
        """Put the measured chassis, including height, on a MoveIt robot state.

        The pose is already in the world. An empty frame id makes MoveIt try to
        transform it into world, fail, and leave the floating joint at the
        origin, so RViz and the arm both start to the left of the Isaac robot.
        """
        live = pose is None
        pose = self.base_pose if pose is None else pose
        if pose is None:
            return robot_state
        transform = Transform()
        transform.translation.x = float(pose[0])
        transform.translation.y = float(pose[1])
        transform.translation.z = float(self.base_height)
        if live and self.base_quat is not None:
            qx, qy, qz, qw = self.base_quat
        else:
            yaw = float(pose[2])
            qx, qy = 0.0, 0.0
            qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        transform.rotation.x = float(qx)
        transform.rotation.y = float(qy)
        transform.rotation.z = float(qz)
        transform.rotation.w = float(qw)
        multi = MultiDOFJointState()
        multi.header.frame_id = "world"
        multi.joint_names = ["virtual_joint"]
        multi.transforms = [transform]
        robot_state.multi_dof_joint_state = multi
        return robot_state

    def _solve_arm(self, x, y, z, max_joint_delta=None, fixed_lift=None, prefer=None, yaw_bias=0.0, quick=False, avoid_collisions=True, quiet=False, stay=False, chassis=None):
        """Pick a collision-free left-arm solution for a downward tool pose.

        A pose constraint makes MoveIt seed inverse kinematics from the current
        joints. That seed folds Link7 into Link5, so every goal sample is
        rejected even though other solutions are clear.
        """
        if not self.ik.service_is_ready() or not self.validity.service_is_ready():
            return None
        pose = PoseStamped()
        pose.header.frame_id = "world"
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        # Rx(180). w must be set; the message default is 1, and (1,0,0,1)
        # normalizes to Rx(90), which leaves the seal facing sideways.
        base_yaw = 0.0 if self.base_pose is None else self.base_pose[2]
        if chassis is not None:
            base_yaw = float(chassis[2])
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = world_down_quaternion(base_yaw, yaw_bias)
        seeds = []
        # A continuous carry must stay on the elbow it already has. Seeding
        # every 3 cm sample from the tuck pose jumps the joints, the path is
        # rejected, and the arm then stops at every short step.
        if not stay:
            seeds.append(self._outboard_seed())
            mirrored = self._mirrored_arm_seed()
            if mirrored is not None:
                seeds.append(mirrored)
        if self._arm().seed is not None:
            seeds.append(self._arm().seed)
        current = self._current_arm()
        if current is not None:
            seeds.append(current)
        if not quick:
            for _ in range(6):
                seeds.append({name: random.uniform(low, high) for name, (low, high) in self._arm().limits.items()})
        reference = prefer or current or self._arm().seed or {name: 0.0 for name in self._arm().limits}
        preferred = lift_for_tool_z(z)
        # Stay at the current lift for the vertical approach and retreat.
        # Changing it between the pick and the lift-off is what produced the
        # empty torso plan.
        if fixed_lift is not None:
            lifts = [min(LIFT_LIMIT, max(0.0, float(fixed_lift)))]
        else:
            current_lift = min(LIFT_LIMIT, max(0.0, self._lift_now()))
            # While a box is on the cup, changing the lift between two short
            # moves is what makes the next inverse solution disappear.
            lifts = [current_lift]
            if not self._arm().holding:
                for value in self._candidate_lifts(z):
                    if all(abs(value - other) > 0.03 for other in lifts):
                        lifts.append(value)
        rejected = {"ik": 0, "collision": 0, "fk": 0, "joint_delta": 0}
        for lift_index, lift in enumerate(lifts):
            arm_seeds = seeds if lift_index == 0 else seeds[:3]
            best = None
            best_cost = None
            for seed in arm_seeds:
                request = GetPositionIK.Request()
                request.ik_request.group_name = self._arm().group
                request.ik_request.ik_link_name = self._arm().tool
                request.ik_request.pose_stamped = pose
                request.ik_request.avoid_collisions = bool(avoid_collisions)
                request.ik_request.timeout.sec = 0
                request.ik_request.timeout.nanosec = 200000000
                request.ik_request.robot_state = RobotState()
                request.ik_request.robot_state.is_diff = True
                request.ik_request.robot_state.joint_state = self._ik_seed(seed, lift)
                self._stamp_chassis(request.ik_request.robot_state, chassis)
                future = self.ik.call_async(request)
                rclpy.spin_until_future_complete(self, future)
                result = future.result()
                if result is None or result.error_code.val != MoveItErrorCodes.SUCCESS:
                    rejected["ik"] += 1
                    continue
                self._stamp_chassis(result.solution, chassis)
                check = GetStateValidity.Request()
                check.robot_state = result.solution
                check.robot_state.is_diff = True
                check.group_name = self._arm().group
                checked = self.validity.call_async(check)
                rclpy.spin_until_future_complete(self, checked)
                validity = checked.result()
                if validity is None or not validity.valid:
                    rejected["collision"] += 1
                    continue
                if not self._tool_reaches(result.solution, x, y, z):
                    rejected["fk"] += 1
                    continue
                positions = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
                if any(name not in positions for name in self._arm().limits):
                    continue
                solution = {name: float(positions[name]) for name in self._arm().limits}
                solution["linear_Link"] = float(lift)
                solution["waist_pitch_Link"] = float(self.waist_pitch)
                solution["waist_yaw_Link"] = float(self.waist_yaw)
                # A short descent must stay on the current elbow. A distant
                # solution swings the cup off the box and the loose controller
                # goal then reports success anyway.
                if max_joint_delta is not None and current is not None:
                    if any(
                        abs(solution[name] - current[name]) > max_joint_delta for name in self._arm().limits
                    ):
                        rejected["joint_delta"] += 1
                        continue
                cost = sum(abs(solution[name] - reference[name]) for name in self._arm().limits)
                cost += 3.0 * abs(solution["linear_Link"] - preferred)
                if not stay:
                    cost += self._elbow_side_cost(solution)
                if best_cost is None or cost < best_cost:
                    best = solution
                    best_cost = cost
            if best is not None:
                return best
        if not quick and not quiet:
            self.get_logger().warn(f"every inverse candidate failed {rejected},joint step limit {max_joint_delta}")
        return None

    def _tool_reaches(self, robot_state, x, y, z):
        pose = self._forward_tool(robot_state)
        if pose is None:
            return False
        dx = pose.position.x - x
        dy = pose.position.y - y
        dz = pose.position.z - z
        if dx * dx + dy * dy + dz * dz > 0.02 * 0.02:
            return False
        quat = pose.orientation
        down = 1.0 - 2.0 * (quat.x * quat.x + quat.y * quat.y)
        return down < -0.9

    def _forward_tool(self, robot_state):
        if not self.fk.service_is_ready():
            return None
        request = GetPositionFK.Request()
        request.header.frame_id = "world"
        request.fk_link_names = [self._arm().tool]
        if "virtual_joint" not in robot_state.multi_dof_joint_state.joint_names:
            self._stamp_chassis(robot_state)
        request.robot_state = robot_state
        future = self.fk.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        if result is None or result.error_code.val != MoveItErrorCodes.SUCCESS or not result.pose_stamped:
            return None
        return result.pose_stamped[0].pose

    def _measured_tool(self):
        if self.joint_state is None:
            return None
        state = RobotState()
        state.joint_state = self.joint_state
        return self._forward_tool(state)

    def _wait_tool(self, x, y, z, timeout, tolerance=0.035):
        """Isaac often finishes the last centimetres after the controller says done."""
        end = self.get_clock().now() + Duration(seconds=timeout)
        while rclpy.ok() and self.get_clock().now() < end:
            if self._at_tool(x, y, z, tolerance):
                return True
            self.sleep(0.1)
        return False

    def _place_sample(self, x, y, z):
        pose = self._measured_tool()
        if pose is None:
            return None
        current = (pose.position.x, pose.position.y, pose.position.z)
        horizontal = math.hypot(current[0] - x, current[1] - y)
        return current, horizontal, current[2] - z

    def _wait_stopped(self, x, y, z, hold=0.25, timeout=3.0):
        """Last sample after the tool stops moving. It may still be short of the slot."""
        deadline = self.get_clock().now() + Duration(seconds=timeout)
        since = None
        previous = None
        last = None
        while rclpy.ok() and self.get_clock().now() < deadline:
            sample = self._place_sample(x, y, z)
            if sample is None:
                since = None
                self.sleep(0.05)
                continue
            current = sample[0]
            jumped = previous is not None and math.dist(current, previous) > 0.002
            previous = current
            last = sample
            if not jumped:
                if since is None:
                    since = self.get_clock().now()
                elif self.get_clock().now() - since >= Duration(seconds=hold):
                    return sample
            else:
                since = None
            self.sleep(0.05)
        return last

    def _place_pose_ok(self, horizontal, high):
        # 2 cm is what this wrist can hold at the deck. More than that, or
        # still above the slot, drops the box on its edge.
        return horizontal <= 0.02 and high <= 0.004

    def _release_when_settled(self, x, y, z):
        """Open the cup once the lip has stopped and is on the slot.

        Returns the world XY where the box actually is, or None to keep holding.
        """
        self.get_logger().info("keep the grasp and release only after the tip settles")
        overhead = getattr(self, "_release_overhead", False)
        sample = self._wait_stopped(x, y, z, hold=0.8)
        if sample is not None and not self._place_pose_ok(sample[1], sample[2]) and not overhead:
            self.get_logger().warn(
                f"after stopping, lateral error {sample[1] * 100:.1f} cm, height {sample[2] * 100:.1f} cm, align once more"
            )
            self._move_tool_direct(x, y, z, "place alignment", 0.02, False, wait=4.0)
            sample = self._wait_stopped(x, y, z, hold=0.8)
        if sample is None or sample[1] > 0.02 or (not overhead and not self._place_pose_ok(sample[1], sample[2])):
            self._log_tool("the place has not settled", x, y, z)
            self.get_logger().error("the tip has not stopped on the slot, not releasing.")
            self._release_overhead = False
            return None
        self._release_overhead = False
        current, horizontal, high = sample
        self.get_logger().info(
            f"place settled, lateral {horizontal * 100:.1f} cm, height error {high * 100:.1f} cm, press, then release"
        )
        world_x, world_y = current[0], current[1]
        if not self._held_box_aligned():
            return None
        # The box is on the cell, but still moving with the cup. Opening now
        # lets it slide. Keep the seal for a moment, then wait before lifting.
        self.sleep(0.8)
        self.set_suction(False)
        self.sleep(1.5)
        return world_x, world_y

    def _at_tool(self, x, y, z, tolerance=0.035):
        pose = self._measured_tool()
        if pose is None:
            return False
        dx = pose.position.x - x
        dy = pose.position.y - y
        dz = pose.position.z - z
        return dx * dx + dy * dy + dz * dz <= tolerance * tolerance

    def _log_tool(self, label, x, y, z):
        pose = self._measured_tool()
        if pose is None:
            self.get_logger().warn(f"{label} no joint feedback, cannot confirm the tool pose")
            return
        self.get_logger().info(
            f"{label} measured ({pose.position.x:.3f}, {pose.position.y:.3f}, {pose.position.z:.3f}),"
            f"goal ({x:.3f}, {y:.3f}, {z:.3f})"
        )

    def _carry_detour(self, pose, goal_x, goal_y, z):
        """A nearby cup pose that still has an inverse solution.

        The straight sample can sit inside the stack. A few centimetres to
        either side, or a shorter step, often does not.
        """
        dx = goal_x - pose.position.x
        dy = goal_y - pose.position.y
        length = math.hypot(dx, dy)
        if length < 1e-4:
            return None
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        current_gap = length
        best = None
        best_gap = current_gap - 0.01
        samples = []
        for along in (0.02, 0.035):
            for side in (0.0, 0.03, -0.03, 0.05, -0.05):
                samples.append((
                    pose.position.x + ux * along + px * side,
                    pose.position.y + uy * along + py * side,
                    z,
                ))
        samples.append((pose.position.x + ux * 0.03, pose.position.y + uy * 0.03, z + 0.05))
        for tx, ty, tz in samples:
            if self._solve_arm(tx, ty, tz, max_joint_delta=0.9, quick=True) is None:
                continue
            gap = math.hypot(goal_x - tx, goal_y - ty)
            if gap < best_gap:
                best = (tx, ty, tz)
                best_gap = gap
        return best

    def _lift_carried_slowly(self, x, y, z, label):
        """Raise a held box on the current elbow. A fast plan swings the cup and the seal breaks."""
        pose = self._measured_tool()
        if pose is None:
            return False
        rise = z - pose.position.z
        if rise > 0.02:
            target_lift = min(LIFT_LIMIT, self._lift_now() + rise)
            if target_lift > self._lift_now() + 0.01:
                self.get_logger().info(f"{label}raise only the lift {rise * 100:.1f} cm, the arm stays still")
                if self._follow_lift(target_lift, 0.05):
                    pose = self._measured_tool()
                    if pose is not None and pose.position.z >= z - 0.03:
                        self._log_tool(label, x, y, z)
                        return True
        current = self._current_arm()
        solved = self._solve_arm(
            x, y, z, fixed_lift=self._lift_now(), prefer=current, quick=True, stay=True
        )
        if solved is None:
            solved = self._solve_arm(x, y, z, fixed_lift=self._lift_now(), stay=True)
        if solved is None:
            self.get_logger().error(f"{label} has no slow downward solution")
            return False
        arm = {name: solved[name] for name in self._arm().limits}
        self.get_logger().info(f"{label}raise slowly to ({x:.3f}, {y:.3f}, {z:.3f})")
        if not self._follow_arm(arm, 0.12):
            return False
        self._arm().seed = arm
        if self._wait_tool(x, y, z, 4.0, 0.05):
            self._log_tool(label, x, y, z)
            return True
        self._log_tool(label, x, y, z)
        pose = self._measured_tool()
        return pose is not None and pose.position.z >= z - 0.04

    def _carry_once(self, x, y, z, label):
        """One smooth move to a carry waypoint. No 4 cm stops."""
        current = self._current_arm()
        solved = self._solve_arm(
            x, y, z, fixed_lift=self._lift_now(), prefer=current, quick=True, stay=True
        )
        if solved is None:
            solved = self._solve_arm(x, y, z, fixed_lift=self._lift_now(), stay=True)
        if solved is None:
            self.get_logger().error(f"{label} has no single-move solution")
            return False
        arm = {name: solved[name] for name in self._arm().limits}
        self.get_logger().info(f"{label}in one move ({x:.3f}, {y:.3f}, {z:.3f})")
        if not self._follow_arm(arm, 0.8):
            return False
        self._arm().seed = arm
        if self._wait_tool(x, y, z, 3.0, 0.05):
            self._log_tool(label, x, y, z)
            return True
        pose = self._measured_tool()
        if pose is not None and math.hypot(pose.position.x - x, pose.position.y - y) < 0.06:
            self._log_tool(label, x, y, z)
            self.get_logger().warn(f"{label}tracking is a little slow; continue as arrived")
            return True
        self._log_tool(label, x, y, z)
        return False

    def _move_carry_xy(self, x, y, z, label, step=0.04):
        """Slide the carried box sideways, detouring around points with no solution."""
        del step
        for _ in range(16):
            pose = self._measured_tool()
            if pose is None:
                return False
            gap = math.hypot(x - pose.position.x, y - pose.position.y)
            if gap < 0.03:
                return True
            stride = min(0.04, gap)
            scale = stride / gap
            tx = pose.position.x + (x - pose.position.x) * scale
            ty = pose.position.y + (y - pose.position.y) * scale
            before = (pose.position.x, pose.position.y)
            if self._move_tool_direct(tx, ty, z, label, 0.03, False):
                pose = self._measured_tool()
                if pose is not None and math.hypot(pose.position.x - before[0], pose.position.y - before[1]) >= 0.015:
                    continue
            near = self._carry_detour(self._measured_tool() or pose, x, y, z)
            if near is None:
                pose = self._measured_tool()
                if pose is not None and abs(pose.position.y) >= 0.28:
                    self.get_logger().warn(
                        f"{label} no inverse solution ahead; stopping at the reachable point "
                        f"({pose.position.x:.3f}, {pose.position.y:.3f}),"
                        f"still {gap * 100:.0f} cm"
                    )
                    return True
                self._log_tool(label, x, y, z)
                return False
            self.get_logger().info(
                f"{label} no inverse solution here; move smoothly to a nearby ({near[0]:.3f}, {near[1]:.3f}, {near[2]:.3f})"
            )
            if not self._move_tool_direct(near[0], near[1], near[2], label, 0.04, False):
                self._log_tool(label, near[0], near[1], near[2])
                return False
        pose = self._measured_tool()
        return pose is not None and math.hypot(x - pose.position.x, y - pose.position.y) < 0.08

    def _carry_path_solutions(self, goals, z, spacing=0.04, max_step=0.6):
        """Solve every sample of a carry path before moving, each seeded from the one before.

        Returns one joint dict per sample, or None as soon as a sample has no
        collision-free solution or the elbow would jump more than ``max_step``
        rad between neighbours. The caller then falls back to short steps.
        """
        pose = self._measured_tool()
        current = self._current_arm()
        if pose is None or current is None:
            return None
        limits = self._arm().limits
        points = densify_path([(pose.position.x, pose.position.y)] + list(goals), spacing)
        lift = min(LIFT_LIMIT, max(0.0, self._lift_now()))
        saved_seed = self._arm().seed
        previous = {name: float(current[name]) for name in limits}
        solutions = []
        try:
            for x, y in points[1:]:
                self._arm().seed = dict(previous)
                solved = self._solve_arm(
                    x, y, z, fixed_lift=lift, prefer=previous, quick=True, stay=True
                )
                if solved is None:
                    self.get_logger().warn(f"retract sample ({x:.3f}, {y:.3f}) has no continuous solution")
                    return None
                if any(abs(solved[name] - previous[name]) > max_step for name in limits):
                    self.get_logger().warn(f"retract samples jump by more than {max_step:.2f} rad")
                    return None
                previous = {name: float(solved[name]) for name in limits}
                solutions.append(previous)
        finally:
            self._arm().seed = saved_seed
        return solutions

    def _follow_joint_path(self, solutions, speed, label):
        """Send every solved sample as one trajectory. The arm does not stop between them."""
        client = self._arm().trajectory
        names = tuple(self._arm().limits)
        if not client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error(f"not connected to {label} trajectory, cannot move smoothly")
            return False
        start = []
        for name in names:
            value = self._joint_position(name)
            if value is None:
                self.get_logger().error(f"{label}missing joint {name}")
                return False
            start.append(value)
        waypoints = [start] + [[solution[name] for name in names] for solution in solutions]
        times, velocities = joint_timeline(waypoints, speed)
        trajectory = JointTrajectory()
        trajectory.joint_names = list(names)
        for index in range(1, len(waypoints)):
            point = JointTrajectoryPoint()
            point.positions = [float(value) for value in waypoints[index]]
            point.velocities = [float(value) for value in velocities[index]]
            point.time_from_start.sec = int(times[index])
            point.time_from_start.nanosec = int((times[index] % 1.0) * 1e9)
            trajectory.points.append(point)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        self.get_logger().info(
            f"{label}continuous motion {times[-1]:.1f} s,{len(solutions)} samples, no stop in between"
        )
        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label}trajectory was rejected")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None or wrapped.result.error_code != 0:
            code = None if wrapped is None else wrapped.result.error_code
            self.get_logger().error(f"{label}trajectory did not finish, error {code}")
            return False
        return True

    def _move_carry_path(self, goals, z, label, speed=0.5):
        """Carry the box through several points as one continuous arm move.

        True: arrived. False: the move ran and missed. None: no continuous path
        could be solved, nothing moved, and the caller should use short steps.
        """
        solutions = self._carry_path_solutions(goals, z)
        if not solutions:
            return None
        if not self._follow_joint_path(solutions, speed, label):
            return False
        x, y = goals[-1]
        if not self._wait_tool(x, y, z, 3.0, 0.035):
            self._log_tool(label, x, y, z)
            self.get_logger().error(f"{label} the cup did not reach the end of the continuous path")
            return False
        self._arm().seed = dict(solutions[-1])
        self._log_tool(label, x, y, z)
        return True

    def _move_cartesian(self, x, y, z, label, step=0.04):
        """Walk the cup in short straight segments so it can leave the chest."""
        pose = self._measured_tool()
        if pose is None:
            return self._move_tool_direct(x, y, z, label, 0.025, False)
        cx, cy, cz = pose.position.x, pose.position.y, pose.position.z
        distance = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        count = max(1, int(math.ceil(distance / step)))
        for index in range(1, count + 1):
            fraction = index / count
            if not self._move_tool_direct(
                cx + (x - cx) * fraction,
                cy + (y - cy) * fraction,
                cz + (z - cz) * fraction,
                label,
                0.025,
                False,
            ):
                return False
        return True

    def _move_tool(self, x, y, z, label, carry_tolerance=None):
        # A single joint-space plan from the hover pose down to the box swings
        # out to the side. The controller then aborts on that arc (-4) and the
        # cup never meets the cardboard. Short vertical steps stay over the box.
        if label in ("lift", "lift again"):
            return self._lift_carried_slowly(x, y, z, label)
        if carry_tolerance is not None:
            return self._move_tool_direct(
                x, y, z, label, carry_tolerance, False, wait=4.0
            )
        if self._mostly_vertical(x, y, z):
            return self._move_vertical(x, y, z, label)
        return self._move_tool_direct(x, y, z, label)

    def _mostly_vertical(self, x, y, z):
        pose = self._measured_tool()
        if pose is None:
            return False
        horizontal = math.hypot(x - pose.position.x, y - pose.position.y)
        return horizontal <= 0.06 and abs(z - pose.position.z) > 0.05

    def _hold_xy(self, x, y, z):
        """Stay over the slot before dropping further. A sideways lag drops the box."""
        for _ in range(2):
            pose = self._measured_tool()
            if pose is None:
                return False
            horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
            high = pose.position.z - z
            if horizontal <= 0.012 and high <= 0.012:
                return True
            self.get_logger().warn(
                f"place lateral {horizontal * 100:.1f} cm, too high by {max(high, 0.0) * 100:.1f} cm,"
                "stop at this height and align again"
            )
            self._move_tool_direct(x, y, z, "place alignment", 0.012, False, wait=4.0)
        pose = self._measured_tool()
        if pose is None:
            return False
        horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
        if horizontal > 0.012 or pose.position.z > z + 0.012:
            self._log_tool("place is not aligned", x, y, z)
            return False
        return True

    def _settle_over(self, x, y, z, label, tolerance):
        """Do not open the cup until the measured lip is on this pose."""
        for _ in range(3):
            if self._at_tool(x, y, z, tolerance):
                self._log_tool(f"{label} aligned", x, y, z)
                return True
            self.get_logger().warn(f"{label} not aligned yet, try once more")
            self._aim_arm(x, y, z, z, correct_bias=True)
        if self._at_tool(x, y, z, tolerance):
            self._log_tool(f"{label} aligned", x, y, z)
            return True
        self._log_tool(f"{label} error is too large", x, y, z)
        return False

    def _realign_above(self, x, y, hover_z):
        """Move the cup back over the box while it stays at the hover height.

        The shared lift cannot come down until the cup is already above the
        cardboard. A sideways correction at hover height does not sweep the box.
        """
        pose = self._measured_tool()
        if pose is None:
            return False
        gap = math.hypot(pose.position.x - x, pose.position.y - y)
        self.get_logger().warn(
            f"before the lift, the cup is off the box center {gap * 100:.1f} cm, align above first"
        )
        solved = self._solve_arm(x, y, hover_z, fixed_lift=self._lift_now())
        if solved is None:
            return False
        arm = {name: solved[name] for name in self._arm().limits}
        if not self._arm_path_stays_over(arm, x, y, hover_z):
            self.get_logger().warn("the alignment path would sweep across the box, no lateral move")
            return False
        return self._follow_arm(arm, 0.25)

    def _match_pick_lift(self, reserve):
        """Put the shared lift at the same approach height the first hand used.

        The holding arm extends by the same amount first, so its box stays up
        while the column comes back down. Extra lift is not added after that.
        """
        drop = self._lift_now() - reserve
        if drop <= 0.01:
            return True
        self.get_logger().info(
            f"before the pick, return the lift to {reserve:.2f} m, the same as when the other hand grasped,"
            f"raise that hand first {drop * 100:.1f} cm"
        )
        climbed = self._raise_other_held(drop)
        target = max(reserve, self._lift_now() - climbed)
        if climbed + 0.01 < drop:
            self.get_logger().warn(
                f"the other hand is raised only {climbed * 100:.1f} cm, lift moves to {target:.2f} m, not raising any further"
            )
        if self._lift_now() - target > 0.01 and not self._follow_lift(target, 0.16):
            return False
        self._lift_floor = self._lift_now()
        return True

    def _raise_other_held(self, height):
        """Lift the other cup in one continuous move before the shared lift descends.

        The samples stay on the current elbow and over the box, then go out as
        a single trajectory. Stopping every 4 cm is what made this stretch stutter.
        Returns how far the cup actually rose.
        """
        if height <= 0.005:
            return float(max(height, 0.0))
        saved = self.side
        climbed_done = None
        for name, arm in self._arms.items():
            if name == saved or not arm.holding:
                continue
            self._use(name)
            tool = self._measured_tool()
            current = self._current_arm()
            if tool is None or current is None:
                self._use(saved)
                return 0.0 if climbed_done is None else climbed_done
            solutions = []
            previous = {joint: float(current[joint]) for joint in self._arm().limits}
            climbed = 0.0
            z = tool.position.z
            while climbed < height - 0.005:
                step = min(0.04, height - climbed)
                solved = self._solve_arm(
                    tool.position.x, tool.position.y, z + step,
                    max_joint_delta=0.6, fixed_lift=self._lift_now(),
                    prefer=previous, stay=True, quiet=True,
                )
                joints = None if solved is None else {
                    joint: solved[joint] for joint in self._arm().limits
                }
                if joints is None or not self._joint_path_stays_over(
                    previous, joints, tool.position.x, tool.position.y, z - 0.01
                ):
                    break
                solutions.append(joints)
                previous = joints
                z += step
                climbed += step
            if not solutions or not self._follow_joint_path(solutions, 0.45, "raise the other hand"):
                self.get_logger().warn("raising the other hand cannot finish in one move, stopped at this one height")
                moved = 0.0
            else:
                moved = climbed
                self._arm().seed = dict(solutions[-1])
            climbed_done = moved if climbed_done is None else min(climbed_done, moved)
        self._use(saved)
        return 0.0 if climbed_done is None else climbed_done

    def _joint_path_stays_over(self, start, joints, x, y, floor_z):
        """True when the blend from start to joints keeps the cup over the box."""
        lift = self._lift_now()
        for index in range(1, 7):
            fraction = index / 6.0
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            mid = {
                name: start[name] + (joints[name] - start[name]) * smooth
                for name in self._arm().limits
            }
            state = RobotState()
            state.joint_state = self._ik_seed(mid, lift)
            pose = self._forward_tool(state)
            if pose is None:
                return False
            if math.hypot(pose.position.x - x, pose.position.y - y) > 0.035:
                return False
            if pose.position.z < floor_z - 0.02:
                return False
        return True

    def _pick_by_lift(self, x, y, z):
        pose = self._measured_tool()
        if pose is None:
            return False
        horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
        drop = pose.position.z - z
        if horizontal > 0.03:
            self.get_logger().warn(
                f"cannot lower only the lift: lateral {horizontal * 100:.1f} cm, still need to descend {drop * 100:.1f} cm"
            )
            return False
        # A retry often leaves the cup already inside the last 2 cm. There is
        # nothing left for the lift to do; the grasp loop sets the real gap.
        if abs(drop) <= 0.02:
            self.get_logger().info(
                f"the cup is already near contact height, still short by {drop * 100:.1f} cm, hand off to suction alignment"
            )
            return True
        if drop < 0.0:
            self.get_logger().warn(
                f"the cup is below contact height {abs(drop) * 100:.1f} cm, raise first, then descend"
            )
            return False
        floor = getattr(self, "_lift_floor", 0.0)
        raw_target = self._lift_now() - drop
        # The lift is already on its stop. Raising the other cup cannot create
        # travel that does not exist, and that swing is what drops the held box.
        if raw_target < -0.01:
            self.get_logger().info(
                f"lift is already at {self._lift_now():.3f} m, do not raise the other hand; the pick arm descends"
            )
            # The forward lean shifts the chassis as the arm goes out, so the
            # first descent can finish on the joints and still be several
            # centimetres high. Solve again from the settled pose.
            for _ in range(3):
                if not self._descend_to_seal(x, y, z):
                    return False
                if self._at_tool(x, y, z, 0.03):
                    return True
                pose = self._measured_tool()
                if pose is None:
                    return False
                horizontal = math.hypot(pose.position.x - x, pose.position.y - y)
                vertical = pose.position.z - z
                self.get_logger().info(
                    f"after the descent the cup is {horizontal * 100:.1f} cm off "
                    f"and {vertical * 100:.1f} cm from the seal"
                )
                if horizontal > 0.03:
                    return False
            return self._at_tool(x, y, z, 0.04)
        # The held box is already at the carry height. Raise that cup by the
        # extra drop first, then the shared lift can come all the way down
        # and the held box ends back at the same height.
        if raw_target < floor - 0.005:
            need = floor - raw_target
            climbed = self._raise_other_held(need)
            if climbed > 0.005:
                self.get_logger().info(
                    f"raise the other hand first {climbed * 100:.1f} cm, lower the lift to the pick height"
                )
                floor = max(raw_target, floor - climbed)
        target_lift = max(floor, raw_target)
        limited = target_lift > self._lift_now() - drop + 0.005
        self.get_logger().info(
            f"the pick lowers only the lift {self._lift_now() - target_lift:.3f} m, the arm stays above the box"
        )
        if abs(target_lift - self._lift_now()) > 0.01 and not self._follow_lift(max(0.0, target_lift), 0.16):
            return False
        if limited:
            self.get_logger().info("the other hand is still holding a box, the arm covers the remaining descent")
            return bool(self._aim_arm(x, y, z, z) and self._at_tool(x, y, z, 0.03))
        pose = self._measured_tool()
        if pose is not None:
            fix = min(LIFT_LIMIT, max(floor, self._lift_now() + (z - pose.position.z)))
            if abs(fix - self._lift_now()) > 0.01 and not self._follow_lift(fix, 0.16):
                return False
        if self._at_tool(x, y, z, 0.03):
            self._log_tool("pickup", x, y, z)
            return True
        self.get_logger().warn("the lift pick is still offset; the arm aligns once more")
        return bool(self._aim_arm(x, y, z, z) and self._at_tool(x, y, z, 0.03))

    def _arm_path_stays_over(self, joints, x, y, floor_z):
        """True when a straight joint move keeps the cup above the box."""
        current = self._current_arm()
        if current is None:
            return False
        lift = self._lift_now()
        for index in range(1, 7):
            fraction = index / 6.0
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            mid = {
                name: current[name] + (joints[name] - current[name]) * smooth
                for name in self._arm().limits
            }
            state = RobotState()
            state.joint_state = self._ik_seed(mid, lift)
            pose = self._forward_tool(state)
            if pose is None:
                return False
            if math.hypot(pose.position.x - x, pose.position.y - y) > 0.035:
                return False
            if pose.position.z < floor_z - 0.02:
                return False
        return True

    def _move_vertical(self, x, y, z, label):
        pose = self._measured_tool()
        cursor = pose.position.z
        direction = 1.0 if z > cursor else -1.0
        # The forearm meets the pickup box on the way down. Allow that contact
        # so inverse kinematics can keep the same elbow instead of swinging aside.
        previous_clearance = self.pick_clearance
        self.pick_clearance = label == "pickup" or previous_clearance
        self._publish_collision_matrix()
        try:
            # The wrist is already over the box. Dropping the lift keeps that
            # pose; re-solving the arm here is what runs out of a nearby elbow.
            if label == "pickup" and self._pick_by_lift(x, y, z):
                return True
            switched = False
            while True:
                remaining = z - cursor
                # Place creeps down. A 4 cm step finishes in the controller
                # while the box is still in the air, and the cup lets go early.
                step = 0.02 if label == "place" else 0.04
                if abs(remaining) <= step + 0.005:
                    target_z = z
                else:
                    target_z = cursor + direction * step
                # The last centimetre has to reach the cardboard. A 2.5 cm
                # sphere used to accept the cup while it was still in the air.
                tolerance = 0.01 if abs(target_z - z) <= 1e-4 else 0.02
                if str(label).startswith("pickup") or str(label).startswith("grasp again"):
                    if abs(target_z - z) <= 1e-4:
                        tolerance = 0.004
                if label == "place":
                    tolerance = 0.012 if abs(target_z - z) <= 1e-4 else 0.018
                reached = self._move_tool_direct(x, y, target_z, label, tolerance, False)
                if not reached and label == "pickup" and not switched:
                    switched = True
                    free = self._solve_arm(x, y, target_z, fixed_lift=self._lift_now())
                    if (
                        free is not None
                        and self._arm_path_stays_over(free, x, y, target_z)
                        and self._follow_arm(free, 0.2)
                    ):
                        self.get_logger().info("the pick changed arm pose; the cup is still above the box")
                        self._arm().seed = {name: free[name] for name in self._arm().limits}
                        reached = True
                    else:
                        self.get_logger().warn("changing pose would lift the cup off the box, stop")
                if label == "place":
                    if not self._hold_xy(x, y, target_z):
                        return False
                elif not reached:
                    return False
                if label == "place":
                    self._record_place_waypoint()
                cursor = target_z
                if abs(cursor - z) <= 1e-4:
                    return True
        finally:
            self.pick_clearance = previous_clearance
            self._publish_collision_matrix()

    def _move_tool_direct(
        self, x, y, z, label, tolerance=0.035, allow_pose_fallback=True, wait=2.0
    ):
        # A short clearance move often has no nearby inverse solution even
        # though the cup is already inside the tolerance. Forcing one swings.
        # Picking is the exception: 1 cm short leaves the seal in the air.
        accept = tolerance
        if str(label).startswith("pickup") or str(label).startswith("grasp again"):
            accept = min(float(tolerance), 0.01)
        if self._at_tool(x, y, z, accept):
            self._log_tool(label, x, y, z)
            return True
        measured = self._measured_tool()
        max_joint_delta = None
        gap = 1.0
        if measured is not None:
            gap = math.sqrt(
                (measured.position.x - x) ** 2
                + (measured.position.y - y) ** 2
                + (measured.position.z - z) ** 2
            )
            if gap < 0.08:
                max_joint_delta = 0.45
        solved = self._solve_arm(x, y, z, max_joint_delta)
        if solved is None and max_joint_delta is not None:
            self.get_logger().warn(f"{label} nearby inverse solutions are not enough; relax the joint step")
            solved = self._solve_arm(x, y, z, max_joint_delta * 2.0)
        if solved is not None:
            arm_only = {name: solved[name] for name in self._arm().limits}
            lift_cmd = float(solved["linear_Link"])
            floor = getattr(self, "_lift_floor", 0.0)
            if floor > 0.01:
                lift_cmd = max(lift_cmd, floor)
            if not self._move_torso(lift_cmd):
                return False
            # The second box is a short drop. Full speed ends the trajectory
            # before Isaac's arm arrives, and the cup opens on the way down.
            velocity = 0.25 if str(label).startswith("place") else 0.45
            if (str(label).startswith("pickup") or str(label).startswith("grasp again")) and gap < 0.03:
                velocity = 0.16
            if str(label).startswith("place"):
                wait = max(wait, 2.0)
            constraints = Constraints()
            for name, value in arm_only.items():
                joint = JointConstraint()
                joint.joint_name = name
                joint.position = float(value)
                joint.tolerance_above = 0.02
                joint.tolerance_below = 0.02
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)
            self.get_logger().info(
                f"{label} ({x:.3f}, {y:.3f}, {z:.3f}) lift {solved['linear_Link']:.3f}"
            )
            if self._arm_at(arm_only, 0.02) and self._at_tool(x, y, z, tolerance):
                self._log_tool(label, x, y, z)
                return True
            # -2 is an empty plan. Accept it only when the measured tool is
            # already on the target; otherwise the arm never left the last pose.
            if self._move(self._arm().group, constraints, velocity) or self._at_tool(x, y, z, tolerance):
                if self._wait_tool(x, y, z, wait, tolerance):
                    self._arm().seed = dict(arm_only)
                    self._log_tool(label, x, y, z)
                    return True
                # Carry may lag a little. Placement must not: a 4 cm miss
                # drops the box beside the previous one.
                if (
                    self._arm().holding
                    and not label.startswith("place")
                    and self._at_tool(x, y, z, tolerance + 0.02)
                ):
                    self._log_tool(label, x, y, z)
                    self.get_logger().warn(f"{label} tracking is a little slow; continue as arrived")
                    return True
            self._log_tool(label, x, y, z)
            self.get_logger().error(f"{label} the arm did not reach the goal")
            return False
        if not allow_pose_fallback:
            self.get_logger().error(f"{label} no inverse solution close to the current pose, the cup must not swing sideways")
            return False
        if not self._move_torso(lift_for_tool_z(z)):
            return False
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z)
        # Rx(180): tool +Z, the seal axis, points down.
        base_yaw = 0.0 if self.base_pose is None else self.base_pose[2]
        (pose.orientation.x, pose.orientation.y, pose.orientation.z,
         pose.orientation.w) = world_down_quaternion(base_yaw)
        position = PositionConstraint()
        position.header.frame_id = "world"
        position.link_name = self._arm().tool
        position.weight = 1.0
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.01]
        position.constraint_region.primitives = [sphere]
        region_pose = Pose()
        region_pose.position = pose.position
        region_pose.orientation.w = 1.0
        position.constraint_region.primitive_poses = [region_pose]
        orientation = OrientationConstraint()
        orientation.header.frame_id = "world"
        orientation.link_name = self._arm().tool
        orientation.orientation = pose.orientation
        orientation.absolute_x_axis_tolerance = 0.35
        orientation.absolute_y_axis_tolerance = 0.35
        orientation.absolute_z_axis_tolerance = 1.5
        orientation.weight = 1.0
        constraints = Constraints()
        constraints.position_constraints = [position]
        constraints.orientation_constraints = [orientation]
        self.get_logger().warn(f"{label} no collision-free inverse solution, using a pose constraint instead")
        self.get_logger().info(f"{label} ({x:.3f}, {y:.3f}, {z:.3f})")
        velocity = 0.25 if str(label).startswith("place") else 0.45
        return self._move(self._arm().group, constraints, velocity)

    def _arm_at(self, joints, tolerance):
        for name, value in joints.items():
            current = self._joint_position(name)
            if current is None or abs(current - value) > tolerance:
                return False
        return True

    def _move(self, group, constraints, velocity=0.15):
        for attempt in range(3):
            code = self._move_once(group, constraints, velocity)
            if code == MoveItErrorCodes.SUCCESS:
                return True
            # -4 is CONTROL_FAILED: the trajectory was dropped before the arm moved,
            # usually because its first point was outside the 0.01 rad start tolerance.
            if code == MoveItErrorCodes.INVALID_MOTION_PLAN:
                self.get_logger().warn(f"{group} invalid path, error -2")
                return False
            retry = code in (MoveItErrorCodes.CONTROL_FAILED, MoveItErrorCodes.TIMED_OUT)
            if not retry or attempt == 2:
                self.get_logger().error(f"{group} planning or execution failed, error {code}")
                return False
            if code == MoveItErrorCodes.TIMED_OUT:
                self.get_logger().warn(f"{group} execution timed out; continue from here")
            else:
                self.get_logger().warn(f"{group} the controller rejected the trajectory; retrying")
            self.sleep(0.4)
        return False

    def _move_once(self, group, constraints, velocity=0.15):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = group
        # RRT* spends the whole time budget shortening the joint-space path.
        # Extra attempts throw that path away and start again.
        request.num_planning_attempts = 1
        request.allowed_planning_time = 3.0
        request.max_velocity_scaling_factor = velocity
        request.max_acceleration_scaling_factor = velocity
        request.pipeline_id = "ompl"
        request.planner_id = "RRTstarkConfigDefault"
        request.start_state.is_diff = True
        self._stamp_chassis(request.start_state)
        request.goal_constraints = [constraints]
        if getattr(self, "_center_joint_path", None) is not None:
            request.path_constraints = self._center_joint_path
        request.workspace_parameters.header.frame_id = "world"
        request.workspace_parameters.min_corner = Vector3(x=-1.5, y=-1.5, z=-0.2)
        request.workspace_parameters.max_corner = Vector3(x=2.0, y=2.5, z=2.2)
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 2
        send = self.move.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{group} goal was rejected")
            return MoveItErrorCodes.FAILURE
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            return MoveItErrorCodes.FAILURE
        return wrapped.result.error_code.val

    def _box(self, object_id, center, size, quat=(0.0, 0.0, 0.0, 1.0)):
        obj = CollisionObject()
        obj.header.frame_id = "world"
        obj.id = object_id
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(size[0]), float(size[1]), float(size[2])]
        pose = Pose()
        pose.position.x = float(center[0])
        pose.position.y = float(center[1])
        pose.position.z = float(center[2])
        pose.orientation.x = float(quat[0])
        pose.orientation.y = float(quat[1])
        pose.orientation.z = float(quat[2])
        pose.orientation.w = float(quat[3])
        obj.primitives = [primitive]
        obj.primitive_poses = [pose]
        obj.operation = CollisionObject.ADD
        return obj

    def _load_srdf_pairs(self):
        srdf = get_package_share_directory("wheel_robot_moveit_config") + "/config/wheel_robot.srdf"
        self._srdf_allowed = set()
        self._srdf_names = []
        for tag in ET.parse(srdf).getroot().findall("disable_collisions"):
            link1 = tag.attrib["link1"]
            link2 = tag.attrib["link2"]
            self._srdf_allowed.add((link1, link2))
            self._srdf_allowed.add((link2, link1))
            if link1 not in self._srdf_names:
                self._srdf_names.append(link1)
            if link2 not in self._srdf_names:
                self._srdf_names.append(link2)

    def _publish_collision_matrix(self):
        """Replace the allowed-collision matrix with the SRDF pairs plus the cup.

        MoveIt stores this matrix as a whole. A later message that names only the
        wrist and a box wipes the adjacent-link pairs, and every plan then starts
        in self-collision.
        """
        links = []
        open_links = []
        place_links = []
        for arm in self._arms.values():
            arm_links = list(arm.ee)
            if self.pick_clearance and arm.name == self.side:
                arm_links = arm_links + arm.upper
            # The Robotiq meshes are inactive in the suction stage, but MoveIt
            # still carries them on the wrist. They have to be allowed against
            # the box or the descent stops about 10 cm up.
            grippers = [
                name for name in GRIPPER_LINKS
                if name.startswith("left_" if arm.name == "left" else "right_")
            ]
            links.extend(arm_links)
            links.extend(grippers)
            if arm.holding and arm.name == self.side:
                place_links.extend(arm_links + grippers)
            elif not arm.holding:
                open_links.extend(arm_links + grippers)
        names = list(self._srdf_names)
        extra = [arm.carried for arm in self._arms.values() if arm.holding]
        for name in links + list(self.scene_ids) + extra:
            if name not in names:
                names.append(name)
        active_id = self._arm().carried if self._arm().holding else None
        hands = {
            arm.carried: set(arm.touch + GRIPPER_LINKS)
            for arm in self._arms.values()
            if arm.holding
        }
        matrix = AllowedCollisionMatrix()
        matrix.entry_names = names
        for name in names:
            entry = AllowedCollisionEntry()
            enabled = []
            for other in names:
                adjacent = (name, other) in self._srdf_allowed
                # The empty cup may touch the scene. The cup that is placing
                # may touch only the stand, the pallet, and the box under it.
                # The other hand's box stays solid against the stack.
                cup_on_object = (
                    (name in open_links and other in self.scene_ids)
                    or (other in open_links and name in self.scene_ids)
                    or (name in place_links and other in self.place_supports)
                    or (other in place_links and name in self.place_supports)
                )
                held_on_support = active_id is not None and (
                    (name == active_id and other in self.place_supports)
                    or (other == active_id and name in self.place_supports)
                )
                held_on_hand = False
                for carried_id, hand in hands.items():
                    if (name == carried_id and other in hand) or (other == carried_id and name in hand):
                        held_on_hand = True
                        break
                enabled.append(adjacent or cup_on_object or held_on_support or held_on_hand)
            entry.enabled = enabled
            matrix.entry_values.append(entry)
        scene = PlanningScene()
        scene.is_diff = True
        scene.allowed_collision_matrix = matrix
        if not self._call_scene(scene):
            self.get_logger().error("the collision matrix was not written. restart isaac_moveit. launch.py and run again.")
            return False
        return True

    def _apply_scene(self, objects):
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = list(objects)
        if not self._call_scene(scene):
            self.get_logger().error("apply_planning_scene returned failure")
            return False
        return self._publish_collision_matrix()

    def _call_scene(self, scene):
        request = ApplyPlanningScene.Request()
        request.scene = scene
        future = self.scene.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        return result is not None and result.success

    def _attach_carried(self, remove_pickup=True):
        arm = self._arm()
        measured = self.box_poses.get(arm.box_index)
        tool = self._measured_tool()
        if measured is None or len(measured) != 7 or tool is None or not self._poses_fresh():
            self.get_logger().error("no measured grasp pose, cannot attach the box")
            return False
        bx, by = measured[0], measured[1]
        quat = tuple(measured[3:])
        parent = (tool.position.x,tool.position.y,tool.position.z,
                  tool.orientation.x,tool.orientation.y,tool.orientation.z,tool.orientation.w)
        grasp = relative_pose(parent,(bx,by,measured[2],*quat))
        arm.box_drop = tool.position.z-measured[2]
        remove = self._box("pickup", pickup_center(), BOX)
        remove.operation = CollisionObject.REMOVE
        arm = self._arm()
        carried = CollisionObject()
        carried.header.frame_id = arm.tool
        carried.id = arm.carried
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        # 2 cm inset on each side. Packed slots share a face, so a full-size
        # carried box touches its neighbors even when it is centered. The inset
        # still blocks a descent that has drifted more than 2 cm into one.
        primitive.dimensions = [BOX[0] - 0.04, BOX[1] - 0.04, BOX[2]]
        pose = Pose()
        # Preserve the actual physical box pose instead of assuming a
        # centered, perfectly aligned grasp on every pickup.
        pose.position.x,pose.position.y,pose.position.z = grasp[:3]
        (pose.orientation.x,pose.orientation.y,pose.orientation.z,
         pose.orientation.w) = grasp[3:]
        carried.primitives = [primitive]
        carried.primitive_poses = [pose]
        carried.operation = CollisionObject.ADD
        attached = AttachedCollisionObject()
        attached.link_name = arm.tool
        attached.object = carried
        attached.touch_links = arm.touch + GRIPPER_LINKS
        scene = PlanningScene()
        scene.is_diff = True
        if remove_pickup:
            scene.world.collision_objects = [remove]
        scene.robot_state.attached_collision_objects = [attached]
        scene.robot_state.is_diff = True
        if not self._call_scene(scene):
            return False
        self._arm().holding = True
        self.place_supports = {"stand", "pallet"}
        if remove_pickup:
            self.world_boxes = [item for item in self.world_boxes if item[0] != "pickup"]
            if "pickup" in self.scene_ids:
                self.scene_ids.remove("pickup")
        return self._publish_collision_matrix()

    def _detach_at(self, index, center):
        arm = self._arm()
        remove = CollisionObject()
        remove.id = arm.carried
        remove.operation = CollisionObject.REMOVE
        attached = AttachedCollisionObject()
        attached.link_name = arm.tool
        attached.object = remove
        box_index = arm.box_index if arm.box_index is not None else index
        placed_id = f"placed_{box_index}"
        size = getattr(self, "_placed_size", BOX)
        placed = self._box(placed_id, (center[0], center[1], center[2]), size)
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [placed]
        scene.robot_state.attached_collision_objects = [attached]
        scene.robot_state.is_diff = True
        if not self._call_scene(scene):
            return False
        # Detaching with REMOVE transfers the attached shape back to the world
        # under its old ID. Remove that duplicate in a SECOND scene update:
        # world updates are processed before attached-object updates.
        cleanup = PlanningScene()
        cleanup.is_diff = True
        cleanup.world.collision_objects = [remove]
        if not self._call_scene(cleanup):
            return False
        if not self.get_scene.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("cannot verify the release scene: get_planning_scene is unavailable")
            return False
        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES
            | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        )
        future = self.get_scene.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        if result is None:
            return False
        world = {obj.id for obj in result.scene.world.collision_objects}
        attached_ids = {
            obj.object.id for obj in result.scene.robot_state.attached_collision_objects
        }
        if arm.carried in world or arm.carried in attached_ids or placed_id not in world:
            self.get_logger().error(
                f"release scene is inconsistent: world={sorted(world)},attached={sorted(attached_ids)}"
            )
            return False
        self._arm().holding = False
        self._arm().box_index = None
        # _sync_scene applies each placed box's measured quaternion, so the
        # scene list keeps the box's own size; the quarter turn comes from
        # that quaternion. Only the object written above is axis-aligned.
        self.world_boxes.append((placed_id, center, BOX))
        self.scene_ids.append(placed_id)
        if not self._publish_collision_matrix():
            return False
        self.get_logger().info(f"release scene confirmed:{placed_id} is on the support,{arm.carried} cleared")
        return True


def main():
    rclpy.init()
    node = StackBoxes()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()