"""Stack the 11-carton layer on the AprilTag pallet, 9 layers high.

Two modes share one node:

* Default: the ten cartons around the centre are already on the pallet, and
  only the 11th (the centre) is picked and lowered with the torso-pitch path.

      ros2 run wheel_robot_stack stack_eleven --ros-args \\
        -p eleventh:=true -p preplaced_ring:=true -p execute:=true

* ``full_stack:=true``: every slot of every layer, 99 cartons, from
  ``start_slot`` on. One carton per trip. For each slot the chassis translates
  on the shortest route around the pallet, holding its heading, to a park
  just outside the carton edge nearest that cell, then turns in place so +X
  faces the cell square to that edge. Back at the stand it turns to face the
  box. The arm and the cup do not move while the chassis drives or turns.
  Every slot is placed with the torso lean; edge-row cartons are turned a
  quarter turn by the cup.

      SHOW_WINDOW=1 ELEVEN_START=0 python play_eleven.py
      ros2 run wheel_robot_stack stack_eleven --ros-args \\
        -p full_stack:=true -p start_slot:=0 -p execute:=true

  ``start_slot`` must match ``ELEVEN_START``: the play script lays out the
  slots before it, and the stand carton is box_<start_slot>. ``max_boxes``
  limits how many slots this run places.

``execute:=false`` prints the plan and does not move the robot.
"""

import math

import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter

from wheel_robot_stack import pattern as pattern_mod
from wheel_robot_stack import stack_boxes as stack_mod
from wheel_robot_stack.eleven import (
    BOX,
    PARK_TURN_TOLERANCE,
    all_slots,
    box_size,
    center_plan,
    edge_park,
    format_plan,
    nearest_edge,
    park_turn_gap,
    pickup_turn_point,
)
from wheel_robot_stack.pattern import CONTACT_PRESS, LIP_FACE
from wheel_robot_stack.stack_boxes import StackBoxes


class StackEleven(StackBoxes):
    def __init__(self):
        super().__init__()
        self.declare_parameter("eleventh", True)
        self.declare_parameter("full_stack", False)
        self.declare_parameter("start_slot", 0)
        self.ring_count = 10
        self.center_label = 11

    def run(self):
        full = bool(self.get_parameter("full_stack").value)
        for line in (self._full_plan_text() if full else format_plan()).splitlines():
            self.get_logger().info(line)
        if not bool(self.get_parameter("execute").value):
            self.get_logger().info("execute:=false, publishing the plan only; the robot stays still")
            return
        self._use_eleven_boxes()
        if full:
            self.face_cells = True
            self.lean_every_slot = True
            self.pickup_turn_at = pickup_turn_point()
            self.set_parameters(
                [
                    Parameter("ninth", Parameter.Type.BOOL, False),
                    Parameter("only_center", Parameter.Type.BOOL, False),
                    Parameter("preplaced_ring", Parameter.Type.BOOL, False),
                    Parameter("start_layer", Parameter.Type.INTEGER, 0),
                ]
            )
            super().run()
            return
        if not bool(self.get_parameter("eleventh").value):
            self.get_logger().error(
                "eleventh:=false. This program places the middle carton; the ten around it stay as they are."
            )
            return
        self.set_parameters(
            [
                Parameter("ninth", Parameter.Type.BOOL, True),
                Parameter("only_center", Parameter.Type.BOOL, True),
                Parameter("max_boxes", Parameter.Type.INTEGER, 1),
            ]
        )
        super().run()

    def _use_eleven_boxes(self):
        """Point the shared place path at the 400 x 300 x 100 mm carton."""
        pattern_mod.BOX = BOX
        stack_mod.BOX = BOX
        stack_mod.center_place_plan = center_plan
        drop = BOX[2] / 2.0 + LIP_FACE - CONTACT_PRESS
        for arm in self._arms.values():
            arm.box_drop = drop

    # -- full-stack hooks ---------------------------------------------------

    def _start_slot(self):
        return max(0, int(self.get_parameter("start_slot").value))

    def _stack_slots(self, reach):
        if not self.lean_every_slot:
            return super()._stack_slots(reach)
        return [slot for slot in all_slots() if slot.index >= self._start_slot()]

    def _preplaced_count(self, preplaced):
        if not self.lean_every_slot:
            return preplaced
        return self._start_slot()

    def _slot_plan(self, slot):
        return edge_park(slot)

    def _turn_tolerance_for(self, slot):
        # The parks keep 2 cm (1.6 cm beside the stand) while the chassis
        # turns. A stop 2-4 cm off, which the normal 6 cm window accepts, eats
        # that margin, so every park is reached within 1 cm before turning.
        if self.lean_every_slot:
            return PARK_TURN_TOLERANCE
        return None

    def _full_plan_text(self):
        start = self._start_slot()
        slots = [slot for slot in all_slots() if slot.index >= start]
        count = int(self.get_parameter("max_boxes").value)
        if count > 0:
            slots = slots[:count]
        lines = [
            f"11 x 9 stack: slots {start}..{start + len(slots) - 1} of {len(all_slots())}, one carton per trip",
            "drive: translate holding the heading, turn in place to face the cell; at the stand turn to face the box",
            f"pickup turn point ({pickup_turn_point()[0]:.3f}, {pickup_turn_point()[1]:.3f})",
        ]
        for slot in slots[:11]:
            plan = edge_park(slot)
            lines.append(
                f"  slot {slot.index:2d} L{slot.layer + 1} {slot.role:6s} carton yaw {math.degrees(slot.yaw):3.0f}  "
                f"{nearest_edge(slot)[0]:4s} edge park ({plan.base[0]:.3f}, {plan.base[1]:.3f}) "
                f"heading {math.degrees(plan.base[2]):4.0f}  turn gap {park_turn_gap(slot) * 100:.1f} cm  "
                f"shoulder {plan.distance:.2f} m"
            )
        if len(slots) > 11:
            lines.append(f"  ... {len(slots) - 11} more; every layer uses the same parks")
        return "\n".join(lines)

    def _remember_preplaced(self, count, timeout=15.0):
        """Record the cartons already on the pallet, each with its real footprint."""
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
        # Slot n is box_n in both modes: the ring is slots 0..9 of layer 1.
        sizes = [box_size(slot) for slot in all_slots()]
        for index in range(count):
            pose = self.box_poses[index]
            size = sizes[index] if index < len(sizes) else BOX
            self.world_boxes.append((f"placed_{index}", pose[:3], size))
        self.get_logger().info(f"recorded {count} cartons already on the pallet, each with its own footprint")
        return True


def main():
    rclpy.init()
    node = StackEleven()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
