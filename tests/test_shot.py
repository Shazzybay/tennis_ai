"""Tests for shot representation."""

import math

from tennis_ai.court import Court, Point2D, Point3D
from tennis_ai.shot import ShotParameters, compute_velocity_vector, estimate_launch_angle, make_shot


def test_compute_velocity_vector_forward():
    origin = Point3D(0, -11, 1.0)
    target = Point2D(0, 11)
    speed = 30.0
    angle = math.radians(10)

    vel = compute_velocity_vector(origin, target, speed, angle)

    # Should go forward (positive y)
    assert vel.y > 0
    # Should have upward component
    assert vel.z > 0
    # Speed magnitude should match
    actual_speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
    assert abs(actual_speed - speed) < 0.01


def test_compute_velocity_vector_angled():
    origin = Point3D(0, -11, 1.0)
    target = Point2D(4, 8)
    speed = 25.0
    angle = math.radians(15)

    vel = compute_velocity_vector(origin, target, speed, angle)

    # Should have positive x and y
    assert vel.x > 0
    assert vel.y > 0
    assert vel.z > 0


def test_compute_velocity_vector_straight_up():
    origin = Point3D(0, 0, 1.0)
    target = Point2D(0, 0)  # Same position
    speed = 20.0
    angle = math.radians(45)

    vel = compute_velocity_vector(origin, target, speed, angle)
    # Should be purely vertical
    assert abs(vel.x) < 0.01
    assert abs(vel.y) < 0.01
    assert vel.z > 0


def test_estimate_launch_angle():
    court = Court()
    origin = Point3D(0, -11, 1.0)
    target = Point2D(0, 8)
    speed = 30.0

    angle = estimate_launch_angle(origin, target, speed, court)
    assert angle is not None
    assert 0 < angle < math.radians(45)


def test_make_shot():
    court = Court()
    origin = Point3D(0, -11, 1.0)
    params = ShotParameters(
        target=Point2D(3, 8),
        speed=30.0,
        launch_angle=math.radians(12),
    )
    state, vel = make_shot(origin, params, court)
    assert state.position == origin
    assert state.velocity == vel
