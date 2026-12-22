"""Body-frame twist for the swerve base.

Translation holds the travel heading. The chassis yaws in place only when
``turning`` is set, which is the stop at the end of a leg.
"""

import math


# 0: drive only the larger axis (original behaviour). The tile navigator sets 1.
CROSS_TRACK_GAIN = 0.0


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


# Final-approach braking. The cruise law (smooth_drive.travel_twist) already
# brakes on a profile that accounts for the command lag; the final positioning
# below used a fixed speed cap and a proportional yaw rate with no lag model, so
# it stepped past the tight tolerance and reversed (overshoot, then hunting).
# These let the final slide and yaw ease in on the same lag-aware profile.
FINAL_LAG = 0.25        # s, command -> chassis reaction (matches brake_lag)
FINAL_DECEL = 0.20      # m/s^2, planned below the chassis' own ~0.25 so it stops short
FINAL_YAW_DECEL = 1.2   # rad/s^2, yaw braking
FINAL_V_MAX = 0.22      # m/s, cap on the final slide (unchanged from the old cap)
FINAL_W_MAX = 1.1       # rad/s, cap on the final yaw (unchanged from the old cap)


def _stop_speed(distance, accel, lag, v_end=0.0):
    """Highest speed that still brakes to ``v_end`` within ``distance`` given a
    reaction ``lag``. Mirrors smooth_drive.stop_speed (kept local so motion.py
    has no import cycle with smooth_drive). Returns ``v_end`` at distance 0."""
    d = max(0.0, distance) + v_end * lag
    return accel * (-lag + math.sqrt(lag * lag + (2.0 * accel * d + v_end * v_end) / (accel * accel)))


def direction_gap(commanded, measured, min_speed=0.04):
    """Signed angle (rad) from the commanded to the measured planar velocity.

    None while either is slower than ``min_speed`` m/s (starting, stopping,
    re-steering), where the direction says nothing.
    """
    if measured is None:
        return None
    if math.hypot(*commanded) < min_speed or math.hypot(*measured) < min_speed:
        return None
    return wrap(math.atan2(measured[1], measured[0]) - math.atan2(commanded[1], commanded[0]))


def _final_yaw_rate(error):
    """Lag-aware yaw brake: the fastest rate that still stops within the
    remaining heading error given the command lag, so the heading eases in and
    does not overshoot and reverse. Replaces the old proportional law, which
    had no lag model and hunted around the tight final tolerance."""
    rate = min(FINAL_W_MAX, _stop_speed(abs(error), FINAL_YAW_DECEL, FINAL_LAG))
    return math.copysign(rate, error)


def _axis_world(pose, goal, tol):
    """World xy error along one axis. The other axis stays zero.

    Inside the arrival circle the command is zero. Outside it, only the
    larger axis is driven, so a point just off both axes still moves instead
    of sitting with a zero command.
    """
    error_x = goal[0] - pose[0]
    error_y = goal[1] - pose[1]
    if math.hypot(error_x, error_y) <= tol:
        return 0.0, 0.0
    # With CROSS_TRACK_GAIN > 0 the smaller axis is corrected too, so drift
    # off an axis-aligned leg is pulled back while driving (tile navigator:
    # lanes between floor-tag sheets are only a few centimetres wide).
    gain = CROSS_TRACK_GAIN
    if abs(error_x) >= abs(error_y):
        return error_x, gain * error_y
    return gain * error_x, error_y


def _approach_cap(distance):
    """Cruise, then a slow zone near the stop so the chassis does not hit it."""
    if distance > 0.80:
        return 0.65
    if distance > 0.45:
        return 0.22
    if distance > 0.20:
        return 0.12
    return 0.08


def _slide(pose, goal, cap, tol=0.04):
    error_x, error_y = _axis_world(pose, goal, tol)
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    forward = cosine * error_x + sine * error_y
    lateral = -sine * error_x + cosine * error_y
    speed = math.hypot(forward, lateral)
    if speed > cap and speed > 1.0e-6:
        forward *= cap / speed
        lateral *= cap / speed
    return forward, lateral


def finish_step(pose, goal, phase, pos_tol=0.04, yaw_tol=0.05):
    """Slide on one world axis until the point is reached, then yaw in place.

    ``phase`` is ``slide`` or ``yaw``. Once the yaw phase has started it
    ignores position error, so a few centimetres of wheel scrub cannot cancel
    the heading. Returns ``(vx, vy, wz, phase)`` with phase ``done`` when
    both errors are inside tolerance.
    """
    distance = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    error_yaw = wrap(goal[2] - pose[2])
    # Lag-aware slide cap: eases to 0 as the point is reached instead of a fixed
    # creep that steps over the tolerance (overshoot). Was fixed 0.22 / 0.16.
    cap = min(FINAL_V_MAX, _stop_speed(distance, FINAL_DECEL, FINAL_LAG))
    if phase == "yaw":
        if abs(error_yaw) <= yaw_tol:
            if distance <= pos_tol:
                return 0.0, 0.0, 0.0, "done"
            forward, lateral = _slide(pose, goal, cap, pos_tol)
            return forward, lateral, 0.0, "slide"
        return 0.0, 0.0, _final_yaw_rate(error_yaw), "yaw"
    if distance <= pos_tol and abs(error_yaw) <= yaw_tol:
        return 0.0, 0.0, 0.0, "done"
    if distance <= pos_tol:
        return 0.0, 0.0, _final_yaw_rate(error_yaw), "yaw"
    forward, lateral = _slide(pose, goal, cap, pos_tol)
    return forward, lateral, 0.0, "slide"


def holonomic_twist(pose, goal, travel_yaw, turning, pos_tol=0.04, yaw_tol=0.05):
    """``(vx, vy, wz, done)``. ``vx`` and ``vy`` are in the base frame.

    While ``turning`` is false the wheels move along one world axis and the
    yaw rate stays zero, whatever ``travel_yaw`` is. A pure yaw runs only
    when ``turning`` is true and the chassis is already on the point.
    """
    distance = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    if turning:
        error_yaw = wrap(goal[2] - pose[2])
        if abs(error_yaw) <= yaw_tol and distance <= pos_tol:
            return 0.0, 0.0, 0.0, True
        # Reach the point on a straight axis first. Mixing a strafe into the
        # final yaw retargets every steer joint, so the chassis walks off
        # the point and never settles.
        if distance > pos_tol:
            forward, lateral = _slide(pose, goal, 0.22, pos_tol)
            return forward, lateral, 0.0, False
        if abs(error_yaw) > yaw_tol:
            return 0.0, 0.0, _final_yaw_rate(error_yaw), False
        return 0.0, 0.0, 0.0, True
    if distance <= pos_tol:
        return 0.0, 0.0, 0.0, True
    forward, lateral = _slide(pose, goal, _approach_cap(distance), pos_tol)
    speed = math.hypot(forward, lateral)
    if 0.10 < distance < 0.18 and 1.0e-6 < speed < 0.06:
        # Inside the last 10 cm the command is the position error itself, so a
        # 0.12 m/s floor steps over the 4 cm tolerance and the chassis hunts.
        forward *= 0.06 / speed
        lateral *= 0.06 / speed
    return forward, lateral, 0.0, False
