"""Arm joint limits of the Marvin Pilot-CCS M6-40, from the vendor's ccs_m6_40.MvKDCfg.

The URDF joints Link1..Link7 are the vendor's J1..J7 with the same zero and the
same positive direction (checked against the vendor MDH table), and the W1
bridge passes the controller's degrees through unchanged, so these numbers apply
to the simulation and the real arm alike. Both arms share them; the right arm's
mirrored signs keep every range because the ranges that matter are symmetric
(J4 keeps its sign on both arms).

    vendor (deg)   J1 +-170  J2 +-120  J3 +-170  J4 -145..+60
                   J5 +-170  J6 +-60   J7 +-90
    velocity       180 deg/s on every joint
    acceleration   450 deg/s^2 on J1, J2; 900 deg/s^2 on J3..J7

The radian limits below are rounded toward the inside of each range, so a
target at a limit never reads as past it on the controller.

J6 and J7 also limit each other (vendor BD table, one line per sign quadrant of
J6/J7: J7 = a0*J6^2 + a1*J6 + a2 in degrees, a0 = 0, a1 = -+1.025, a2 = +-110.5).
In every quadrant that is the same rule:

    |J7| + 1.025 * |J6| <= 110.5 deg

It only binds once |J6| passes 20 deg (below that J7's own +-90 is tighter).
URDF cannot express it, so IK results and trajectories are checked here.
"""

import math

# (lower, upper) in rad, rounded inward from the vendor degrees.
VENDOR_DEG = {
    1: (-170.0, 170.0),
    2: (-120.0, 120.0),
    3: (-170.0, 170.0),
    4: (-145.0, 60.0),
    5: (-170.0, 170.0),
    6: (-60.0, 60.0),
    7: (-90.0, 90.0),
}


def _inward(value_deg):
    radians = math.radians(value_deg)
    return math.floor(radians * 1e4) / 1e4 if radians > 0 else math.ceil(radians * 1e4) / 1e4


JOINT_LIMITS = {index: (_inward(low), _inward(high)) for index, (low, high) in VENDOR_DEG.items()}
MAX_VELOCITY = _inward(180.0)  # rad/s, every joint
MAX_ACCELERATION = {index: _inward(450.0 if index <= 2 else 900.0) for index in VENDOR_DEG}  # rad/s^2

# J6/J7 coupling, degrees.
J67_SLOPE = 1.025
J67_SUM_DEG = 110.5


def arm_limits(side):
    """{"Link1_L_joint": (lower, upper), ...} for side "L" or "R"."""
    return {f"Link{index}_{side}_joint": bounds for index, bounds in JOINT_LIMITS.items()}


def j67_margin(j6, j7):
    """Degrees left before the J6/J7 self-interference curve. Negative: past it."""
    return J67_SUM_DEG - abs(math.degrees(j7)) - J67_SLOPE * abs(math.degrees(j6))


def j67_ok(j6, j7, margin_deg=0.0):
    return j67_margin(j6, j7) >= margin_deg


def arm_errors(joints, margin=0.0, j67_margin_deg=0.0):
    """Messages for the arm joints of {name: rad} outside the vendor limits.

    Only names of the form Link<n>_<L|R>_joint are checked; others are ignored.
    """
    errors = []
    by_side = {}
    for name, value in joints.items():
        parts = name.split("_")
        if len(parts) != 3 or not parts[0].startswith("Link") or parts[2] != "joint":
            continue
        try:
            index = int(parts[0][4:])
        except ValueError:
            continue
        if index not in JOINT_LIMITS:
            continue
        low, high = JOINT_LIMITS[index]
        if value < low + margin or value > high - margin:
            errors.append(
                f"{name} = {math.degrees(value):.1f} deg outside "
                f"[{math.degrees(low):.1f}, {math.degrees(high):.1f}]"
            )
        by_side.setdefault(parts[1], {})[index] = value
    for side, values in sorted(by_side.items()):
        if 6 in values and 7 in values and not j67_ok(values[6], values[7], j67_margin_deg):
            errors.append(
                f"Link6/Link7_{side}: |J7| + 1.025|J6| = "
                f"{abs(math.degrees(values[7])) + J67_SLOPE * abs(math.degrees(values[6])):.1f} deg "
                f"> {J67_SUM_DEG - j67_margin_deg:.1f} (J6/J7 self-interference)"
            )
    return errors


def within(joints, margin=0.0, j67_margin_deg=0.0):
    return not arm_errors(joints, margin, j67_margin_deg)
