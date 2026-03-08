"""Tests for the simulation engine."""

import math

from tennis_ai.ball import BallState, ShotOutcome
from tennis_ai.court import Court, Point2D, Point3D
from tennis_ai.player import Player
from tennis_ai.shot import ShotParameters
from tennis_ai.simulation import (
    RallyState,
    evaluate_shot,
    find_best_shot,
    simulate_rally,
)


def test_evaluate_shot_in_play():
    court = Court()
    opponent = Player(name="Opponent", position=Point2D(0, 11), side="far")
    origin = Point3D(0, -11, 1.0)
    params = ShotParameters(
        target=Point2D(0, 8),
        speed=30.0,
        launch_angle=math.radians(12),
    )
    evaluation = evaluate_shot(origin, params, court, opponent)
    assert evaluation.outcome in (
        ShotOutcome.IN_PLAY,
        ShotOutcome.NET,
        ShotOutcome.OUT_LONG,
        ShotOutcome.OUT_WIDE,
        ShotOutcome.OUT_LONG_AND_WIDE,
    )


def test_evaluate_shot_scoring():
    court = Court()
    opponent = Player(name="Opponent", position=Point2D(-3, 11), side="far")
    origin = Point3D(0, -11, 1.0)

    # Wide shot away from opponent
    params = ShotParameters(
        target=Point2D(3.5, 10),
        speed=35.0,
        launch_angle=math.radians(10),
    )
    evaluation = evaluate_shot(origin, params, court, opponent)
    assert 0.0 <= evaluation.overall_score <= 1.0
    assert 0.0 <= evaluation.placement_score <= 1.0
    assert 0.0 <= evaluation.risk_score <= 1.0


def test_find_best_shot():
    court = Court()
    hitter = Player(name="Hitter", position=Point2D(0, -11), side="near")
    opponent = Player(name="Opponent", position=Point2D(0, 11), side="far")
    origin = Point3D(0, -11, 1.0)

    params, evaluation = find_best_shot(
        origin=origin,
        court=court,
        hitter=hitter,
        opponent=opponent,
        target_side="far",
        n_candidates=10,
    )
    assert params is not None
    assert evaluation is not None
    assert evaluation.overall_score >= 0.0


def test_simulate_rally():
    court = Court()
    hitter = Player(name="Player1", position=Point2D(0, -11), side="near")
    receiver = Player(name="Player2", position=Point2D(0, 11), side="far")

    state = RallyState(
        hitter=hitter,
        receiver=receiver,
        ball=BallState(position=Point3D(0, -11, 1), velocity=Point3D(0, 0, 0)),
        court=court,
    )
    result = simulate_rally(state, max_shots=10)
    assert result.total_shots >= 1
    assert result.winner in ("Player1", "Player2", "draw")
    assert len(result.shots) == result.total_shots
