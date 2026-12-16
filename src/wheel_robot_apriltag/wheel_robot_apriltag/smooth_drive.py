"""Smooth travel on the Linkhou swerve chassis: pose blending and velocity shaping.

Three causes of stutter seen in the nav_miss bags, and what here answers each:

* Tag fixes move ``/apriltag/odom`` by 4-8 mm in one sample (every ~0.5 s).
  The drive law turns that into a command step. ``CorrectionBlender`` keeps a
  second world <- odom correction that follows the Kalman one at a bounded
  rate, so the pose composed with wheel odometry has no jumps
  (``/apriltag/odom_smooth``). Tags still pull it in; only the speed of the
  pull is limited.
* The chassis stops and re-steers whenever one body-velocity component
  changes sign (nav_miss_3: all five self-stops at a steady 0.12 m/s came as
  the command direction crossed a multiple of 90 deg; a smooth 79 deg sweep
  inside one quadrant did not stop it). A cross-track term that follows
  millimetre noise flips sign all the time. ``CmdSmoother`` holds such a
  small component at zero instead of reversing it.
* A step speed table (0.65 / 0.22 / 0.12 / 0.08 m/s by distance) and a slow
  zone at every route corner. ``travel_twist`` brakes on a continuous
  profile to the next real stop and only eases to ``corner_speed`` at a
  corner; ``CmdSmoother`` limits acceleration.

Nothing here runs in the final fine positioning at a goal: the navigator
drives that on the raw pose with ``motion.finish_step``.
"""

import math
from dataclasses import dataclass

from wheel_robot_apriltag.motion import wrap


def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2]))


class CorrectionBlender:
    """World <- odom correction that follows a target correction without jumps.

    The step is taken on the chassis pose, not on the correction itself: a
    small yaw change of the correction would otherwise swing the pose by
    ``yaw * |odom position|``, which far from the odom origin is a jump.
    """

    def __init__(self, rate_xy=0.02, rate_yaw=math.radians(1.0), tau=0.3,
                 snap_xy=0.20, snap_yaw=math.radians(8.0)):
        self.rate_xy = rate_xy
        self.rate_yaw = rate_yaw
        self.tau = tau
        self.snap_xy = snap_xy
        self.snap_yaw = snap_yaw
        self.C = None
        self.t = None

    def update(self, target_C, odom_pose, t):
        """Advance to time ``t`` (s) and return the smoothed world pose of ``odom_pose``."""
        if self.C is None or self.t is None:
            self.C, self.t = target_C, t
            return _compose(self.C, odom_pose)
        dt = min(max(t - self.t, 0.0), 0.2)
        self.t = t
        target = _compose(target_C, odom_pose)
        current = _compose(self.C, odom_pose)
        dx, dy = target[0] - current[0], target[1] - current[1]
        dyaw = wrap(target[2] - current[2])
        gap = math.hypot(dx, dy)
        if gap > self.snap_xy or abs(dyaw) > self.snap_yaw:
            # Re-localization or first fix after a long blind stretch: sliding
            # would take seconds of driving on a pose known to be wrong.
            self.C = target_C
            return target
        step_xy = min(self.rate_xy * dt, gap * min(1.0, dt / self.tau))
        step_yaw = min(self.rate_yaw * dt, abs(dyaw) * min(1.0, dt / self.tau))
        scale = step_xy / gap if gap > 1e-9 else 0.0
        new = (current[0] + dx * scale, current[1] + dy * scale, wrap(current[2] + math.copysign(step_yaw, dyaw)))
        self.C = _compose(new, _inverse(odom_pose))
        return new


def stop_speed(distance, accel, lag, v_end=0.0):
    """Highest speed from which the chassis still slows to ``v_end`` within ``distance``.

    The chassis keeps its speed for ``lag`` s before braking at ``accel``; only
    the speed above ``v_end`` costs extra distance during the lag:
    ``(v - v_end) * lag + (v**2 - v_end**2) / (2 * accel) = distance``,
    so ``v == v_end`` at ``distance == 0``.
    """
    d = max(0.0, distance) + v_end * lag
    return accel * (-lag + math.sqrt(lag * lag + (2.0 * accel * d + v_end * v_end) / (accel * accel)))


@dataclass
class TravelConfig:
    v_max: float = 0.15  # cruise, m/s
    v_min: float = 0.02  # creep into the stop tolerance
    decel: float = 0.15  # braking the profile plans with, m/s^2 (below the chassis' own ~0.25)
    lag: float = 0.25  # s from a command change to the chassis reacting (nav_miss_3)
    corner_speed: float = 0.08  # through a route corner that keeps the heading
    corner_cross_tol: float = 0.05  # a corner counts as passed once this close to its line
    corner_lead: float = 0.0  # m before a corner to start the next leg; 0: what the lag and braking need
    cross_gain: float = 1.0  # 1/s on the cross-track error
    cross_max: float = 0.03  # m/s cap on the cross-track term


def corner_lead(cfg, tol):
    """Distance before a corner at which to switch to the next leg.

    The old axis keeps moving for the lag and while it brakes, and the chassis
    is still ``decel * lag`` faster than the command when the switch comes.
    Switching at the corner itself carried the chassis 3-4 cm past it in the
    offline check, and pulling that back reverses the cross-track axis, which
    stops the chassis. The price is that the path cuts inside the corner
    (about 3.5 cm at the defaults).
    """
    if cfg.corner_lead > 0.0:
        return cfg.corner_lead
    v = cfg.corner_speed + cfg.decel * cfg.lag
    return max(tol, v * cfg.lag + v * v / (2.0 * cfg.decel))


def travel_twist(pose, goal, axis, stop_after, corner, cfg, tol):
    """Body ``(forward, lateral, done)`` along one world-axis leg.

    ``axis``: unit world vector of the leg. ``stop_after``: route length (m)
    still to drive past ``goal`` before the chassis has to stop; 0 when it
    stops at ``goal``. ``corner``: the route rolls through ``goal``.
    """
    ex, ey = goal[0] - pose[0], goal[1] - pose[1]
    ax, ay = axis
    along = ex * ax + ey * ay
    cross = -ex * ay + ey * ax
    dist = math.hypot(ex, ey)
    lead = corner_lead(cfg, tol) if corner else 0.0
    if dist <= tol or (corner and along <= lead and abs(cross) <= cfg.corner_cross_tol):
        return 0.0, 0.0, True
    if corner:
        # Down to corner_speed where the next leg takes over (lead before the
        # corner), not at the corner: there the chassis was still at 0.15 m/s.
        speed = min(
            stop_speed(max(0.0, along) + stop_after, cfg.decel, cfg.lag),
            stop_speed(max(0.0, along - lead), cfg.decel, cfg.lag, cfg.corner_speed),
        )
    else:
        speed = stop_speed(abs(along), cfg.decel, cfg.lag)
    speed = min(cfg.v_max, max(cfg.v_min, speed))
    if not corner and abs(along) < 0.5 * tol:
        # On the stop line but off to the side: correct across only, or the
        # creep speed carries the chassis past and it hunts back and forth.
        v_along = 0.0
    else:
        v_along = math.copysign(speed, along)
    v_cross = max(-cfg.cross_max, min(cfg.cross_max, cfg.cross_gain * cross))
    world_x = v_along * ax - v_cross * ay
    world_y = v_along * ay + v_cross * ax
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return c * world_x + s * world_y, -s * world_x + c * world_y, False


class CmdSmoother:
    """Acceleration limit and sign guard on the body (forward, lateral) command.

    Sign guard: while moving, a component that would change sign with less
    than ``flip_speed`` m/s is sent as 0 instead. The Linkhou controller stops
    the chassis to re-steer on every such flip; a few mm/s of cross-track
    correction is not worth a stop. A larger reversal still goes through.
    """

    def __init__(self, accel=0.20, decel=0.30, flip_speed=0.02, moving_speed=0.02):
        self.accel = accel
        self.decel = decel
        self.flip_speed = flip_speed
        self.moving_speed = moving_speed
        self.sign = [0, 0]
        self.reset()

    def reset(self):
        """The chassis was held still. The signs are kept: the wheels keep their steer angle."""
        self.v = [0.0, 0.0]
        self.t = None

    def prefer(self, signs):
        """Seed the sign of an axis that has none yet (e.g. the direction of the next leg).

        A small correction against that sign is then held at 0, so the
        chassis does not reach the corner steered the other way.
        """
        for i in (0, 1):
            if self.sign[i] == 0 and signs[i]:
                self.sign[i] = signs[i]

    def step(self, forward, lateral, t):
        dt = 0.05 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        target = [float(forward), float(lateral)]
        moving = math.hypot(*self.v) > self.moving_speed
        for i in (0, 1):
            s = 0 if abs(target[i]) < 1e-4 else (1 if target[i] > 0 else -1)
            if moving and self.sign[i] and s and s != self.sign[i] and abs(target[i]) < self.flip_speed:
                target[i] = 0.0
        dvx, dvy = target[0] - self.v[0], target[1] - self.v[1]
        change = math.hypot(dvx, dvy)
        limit = (self.accel if math.hypot(*target) > math.hypot(*self.v) else self.decel) * dt
        if change > limit > 0.0:
            dvx, dvy = dvx * limit / change, dvy * limit / change
        self.v = [self.v[0] + dvx, self.v[1] + dvy]
        for i in (0, 1):
            if abs(self.v[i]) > 1e-3:
                self.sign[i] = 1 if self.v[i] > 0 else -1
        return self.v[0], self.v[1]
