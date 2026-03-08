"""Tests for ball physics."""

from tennis_ai.ball import (
    BallState,
    ShotOutcome,
    apply_bounce,
    check_net_crossing,
    classify_landing,
    compute_drag_acceleration,
    simulate_trajectory,
    step_ball,
)
from tennis_ai.court import Court, Point2D, Point3D


def test_ball_state_speed():
    state = BallState(
        position=Point3D(0, 0, 1),
        velocity=Point3D(3, 4, 0),
    )
    assert abs(state.speed - 5.0) < 0.001


def test_ball_state_ground_position():
    state = BallState(
        position=Point3D(1.5, 2.5, 3.0),
        velocity=Point3D(0, 0, 0),
    )
    assert state.ground_position == Point2D(1.5, 2.5)


def test_drag_acceleration():
    vel = Point3D(30.0, 0.0, 0.0)
    drag = compute_drag_acceleration(vel)
    # Drag should oppose velocity
    assert drag.x < 0
    assert abs(drag.y) < 1e-6
    assert abs(drag.z) < 1e-6


def test_drag_zero_velocity():
    drag = compute_drag_acceleration(Point3D(0, 0, 0))
    assert drag == Point3D(0, 0, 0)


def test_step_ball_gravity():
    state = BallState(
        position=Point3D(0, 0, 10),
        velocity=Point3D(0, 0, 0),
    )
    new = step_ball(state, dt=0.01)
    # Ball should fall
    assert new.position.z < 10
    assert new.velocity.z < 0


def test_step_ball_horizontal():
    state = BallState(
        position=Point3D(0, 0, 1),
        velocity=Point3D(30, 0, 0),
    )
    new = step_ball(state, dt=0.01)
    # Ball should move in x
    assert new.position.x > 0
    # Drag should slow it down
    assert new.velocity.x < 30


def test_apply_bounce():
    court = Court()
    state = BallState(
        position=Point3D(0, 5, 0),
        velocity=Point3D(10, 20, -5),
    )
    bounced = apply_bounce(state, court)
    # Vertical velocity should be reversed and reduced
    assert bounced.velocity.z > 0
    assert bounced.velocity.z < 5.0  # COR < 1
    assert bounced.has_bounced
    assert bounced.bounce_count == 1


def test_net_crossing_detected():
    court = Court()
    prev = BallState(position=Point3D(0, -1, 2), velocity=Point3D(0, 10, 0))
    curr = BallState(position=Point3D(0, 1, 2), velocity=Point3D(0, 10, 0))
    clearance = check_net_crossing(prev, curr, court)
    assert clearance is not None
    assert clearance > 0  # Ball clears the net


def test_net_crossing_hit():
    court = Court()
    prev = BallState(position=Point3D(0, -1, 0.5), velocity=Point3D(0, 10, 0))
    curr = BallState(position=Point3D(0, 1, 0.5), velocity=Point3D(0, 10, 0))
    clearance = check_net_crossing(prev, curr, court)
    assert clearance is not None
    assert clearance < 0  # Ball hits the net


def test_no_net_crossing():
    court = Court()
    prev = BallState(position=Point3D(0, 1, 2), velocity=Point3D(0, 10, 0))
    curr = BallState(position=Point3D(0, 2, 2), velocity=Point3D(0, 10, 0))
    assert check_net_crossing(prev, curr, court) is None


def test_classify_landing_in():
    court = Court()
    assert classify_landing(Point2D(0, 5), court) == ShotOutcome.IN_PLAY


def test_classify_landing_out_long():
    court = Court()
    assert classify_landing(Point2D(0, 13), court) == ShotOutcome.OUT_LONG


def test_classify_landing_out_wide():
    court = Court()
    assert classify_landing(Point2D(6, 5), court) == ShotOutcome.OUT_WIDE


def test_simulate_trajectory_basic():
    court = Court()
    # Launch ball from near baseline toward far side
    initial = BallState(
        position=Point3D(0, -11, 1.0),
        velocity=Point3D(0, 25, 5),
    )
    result = simulate_trajectory(initial, court)
    assert result.states is not None
    assert len(result.states) > 1
    assert result.flight_time > 0


def test_simulate_trajectory_net_hit():
    court = Court()
    # Launch ball very low - should hit net
    initial = BallState(
        position=Point3D(0, -2, 0.5),
        velocity=Point3D(0, 10, 0),
    )
    result = simulate_trajectory(initial, court)
    assert result.outcome == ShotOutcome.NET
