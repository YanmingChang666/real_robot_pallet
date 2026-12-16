import math

from wheel_robot_apriltag.smooth_drive import (
    CmdSmoother,
    CorrectionBlender,
    TravelConfig,
    corner_lead,
    stop_speed,
    travel_twist,
)


def test_stop_speed_solves_lag_plus_braking():
    v = stop_speed(0.5, accel=0.15, lag=0.25)
    assert math.isclose(v * 0.25 + v * v / (2 * 0.15), 0.5, rel_tol=1e-9)
    assert stop_speed(0.0, 0.15, 0.25) == 0.0
    assert math.isclose(stop_speed(0.0, 0.15, 0.25, v_end=0.08), 0.08)
    v = stop_speed(0.1, 0.15, 0.25, v_end=0.08)
    assert math.isclose((v - 0.08) * 0.25 + (v * v - 0.0064) / 0.3, 0.1, rel_tol=1e-9)


def test_blender_has_no_jumps_and_converges():
    blender = CorrectionBlender(rate_xy=0.02, tau=0.3)
    odom = (1.5, 0.3, 0.2)
    blender.update((0.0, 0.0, 0.0), odom, 0.0)
    target = (0.008, -0.004, math.radians(0.5))  # a tag fix moved the correction
    previous = blender.update(target, odom, 0.005)
    for k in range(2, 400):
        pose = blender.update(target, odom, 0.005 * k)
        assert math.hypot(pose[0] - previous[0], pose[1] - previous[1]) <= 0.02 * 0.005 + 1e-9
        previous = pose
    goal = (target[0] + math.cos(target[2]) * odom[0] - math.sin(target[2]) * odom[1],
            target[1] + math.sin(target[2]) * odom[0] + math.cos(target[2]) * odom[1])
    assert math.hypot(previous[0] - goal[0], previous[1] - goal[1]) < 1e-4


def test_blender_snaps_on_relocalization():
    blender = CorrectionBlender(snap_xy=0.2)
    blender.update((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    pose = blender.update((0.5, 0.0, 0.0), (0.0, 0.0, 0.0), 0.01)
    assert math.isclose(pose[0], 0.5)


def test_sign_guard_holds_small_reversal_at_zero():
    smoother = CmdSmoother(accel=10.0, decel=10.0, flip_speed=0.02)
    for k in range(10):
        smoother.step(0.15, 0.005, 0.05 * k)
    forward, lateral = smoother.step(0.15, -0.008, 0.5)
    assert forward > 0.1 and lateral == 0.0
    _, lateral = smoother.step(0.15, -0.03, 0.55)  # a real correction still goes through
    assert lateral < 0.0


def test_smoother_limits_acceleration():
    smoother = CmdSmoother(accel=0.2, decel=0.3)
    smoother.step(0.0, 0.0, 0.0)
    forward, _ = smoother.step(0.15, 0.0, 0.05)
    assert math.isclose(forward, 0.2 * 0.05)


def test_travel_rolls_into_a_corner_and_brakes_for_a_stop():
    cfg = TravelConfig(v_max=0.15, corner_speed=0.08)
    lead = corner_lead(cfg, 0.03)
    # Just before the switch point of a corner: still at least corner_speed.
    forward, _, done = travel_twist((0.0, 0.0, 0.0), (lead + 0.002, 0.0), (1.0, 0.0), 1.5, True, cfg, 0.03)
    assert not done and forward >= 0.08
    *_, done = travel_twist((0.0, 0.0, 0.0), (lead - 0.001, 0.0), (1.0, 0.0), 1.5, True, cfg, 0.03)
    assert done
    # Just outside the tolerance of a real stop: creeping.
    forward, _, done = travel_twist((0.0, 0.0, 0.0), (0.035, 0.0), (1.0, 0.0), 0.0, False, cfg, 0.03)
    assert not done and forward < 0.08


def test_cross_track_is_capped():
    cfg = TravelConfig(cross_max=0.03)
    _, lateral, _ = travel_twist((0.0, -0.2, 0.0), (1.0, 0.0), (1.0, 0.0), 0.0, False, cfg, 0.02)
    assert math.isclose(lateral, 0.03)
