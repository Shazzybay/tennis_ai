"""Tests for the player model."""

from tennis_ai.court import Point2D
from tennis_ai.player import Player


def test_player_defaults():
    p = Player(name="Test")
    assert p.name == "Test"
    assert p.side == "near"
    assert p.position == Point2D(0.0, -11.0)


def test_distance_to():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    assert abs(p.distance_to(Point2D(3.0, 4.0)) - 5.0) < 0.001


def test_can_reach_within_racket():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    # Within racket reach (1.5m)
    assert p.can_reach(Point2D(1.0, 0.0), time_available=0.0)


def test_can_reach_with_movement():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    # Far away, but plenty of time
    assert p.can_reach(Point2D(5.0, 0.0), time_available=5.0)


def test_cannot_reach():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    # Very far, very little time
    assert not p.can_reach(Point2D(20.0, 0.0), time_available=0.5)


def test_time_to_reach_already_there():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    assert p.time_to_reach(Point2D(0.5, 0.0)) == 0.0


def test_time_to_reach_far():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    time = p.time_to_reach(Point2D(10.0, 0.0))
    assert time > 0.0
    assert time < 5.0  # Should be reachable within a few seconds


def test_move_toward():
    p = Player(name="Test", position=Point2D(0.0, 0.0))
    target = Point2D(10.0, 0.0)
    moved = p.move_toward(target, dt=0.5)
    assert moved.position.x > 0.0
    assert moved.position.y == 0.0


def test_after_shot():
    p = Player(name="Test", position=Point2D(3.0, -8.0))
    after = p.after_shot()
    assert after.recovery_timer == p.attributes.recovery_time
    assert after.velocity == (0.0, 0.0)
    assert after.position == p.position


def test_ideal_recovery_position():
    near = Player(name="Near", side="near")
    assert near.ideal_recovery_position() == Point2D(0.0, -11.0)
    far = Player(name="Far", side="far", position=Point2D(0.0, 11.0))
    assert far.ideal_recovery_position() == Point2D(0.0, 11.0)


def test_move_with_recovery():
    p = Player(name="Test", position=Point2D(0.0, 0.0), recovery_timer=0.5)
    target = Point2D(10.0, 0.0)
    # Move for less than recovery time - should stay put
    moved = p.move_toward(target, dt=0.3)
    assert moved.position == p.position
    assert moved.recovery_timer > 0.0
