"""Pure helpers for sending one continuous arm move instead of many short ones.

No ROS imports, so they can be tested on their own.
"""
import math


def densify_path(points, spacing):
    """Resample a polyline so no two neighbouring points are farther apart than spacing.

    ``points`` is a list of (x, y). The first point is kept, every corner is kept
    exactly, and each straight piece is split into equal parts.
    """
    if not points:
        return []
    dense = [tuple(points[0])]
    for start, end in zip(points, points[1:]):
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        if length < 1e-9:
            continue
        count = max(1, int(math.ceil(length / spacing - 1e-9)))
        for index in range(1, count + 1):
            fraction = index / count
            dense.append((
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
            ))
    return dense


def joint_timeline(waypoints, speed, min_dt=0.08, ease=2.0):
    """Times and velocities for a joint path that starts and ends at rest.

    ``waypoints`` is a list of joint-position lists; the first one is where the
    arm is now. A segment takes as long as its biggest joint move needs at
    ``speed`` rad/s, but never less than ``min_dt``. The first and last segments
    are stretched by ``ease`` so the arm eases in and out. Velocity at a middle
    point is the central difference, so the arm never stops between points.

    Returns (times, velocities), one entry per waypoint; times[0] is 0.
    """
    if len(waypoints) < 2:
        raise ValueError("need a start and at least one goal")
    count = len(waypoints)
    durations = []
    for before, after in zip(waypoints, waypoints[1:]):
        biggest = max(abs(a - b) for a, b in zip(before, after))
        durations.append(max(min_dt, biggest / float(speed)))
    durations[0] *= ease
    durations[-1] *= ease
    times = [0.0]
    for dt in durations:
        times.append(times[-1] + dt)
    joints = len(waypoints[0])
    velocities = [[0.0] * joints]
    for index in range(1, count - 1):
        span = times[index + 1] - times[index - 1]
        velocities.append([
            (waypoints[index + 1][j] - waypoints[index - 1][j]) / span for j in range(joints)
        ])
    velocities.append([0.0] * joints)
    return times, velocities