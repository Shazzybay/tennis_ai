"""Rally simulation and shot evaluation engine.

Simulates complete rallies, evaluates shot effectiveness, and finds optimal shots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tennis_ai.ball import (
    BallState,
    ShotOutcome,
    TrajectoryResult,
    simulate_trajectory,
)
from tennis_ai.court import Court, Point2D, Point3D
from tennis_ai.player import Player
from tennis_ai.shot import ShotParameters, compute_velocity_vector, estimate_launch_angle


@dataclass
class ShotEvaluation:
    """Evaluation of a shot's effectiveness."""

    trajectory: TrajectoryResult
    outcome: ShotOutcome
    time_pressure: float  # How little time opponent has to reach the ball (lower = better)
    opponent_distance: float  # Distance opponent must cover
    opponent_can_reach: bool  # Whether opponent can physically reach the ball
    placement_score: float  # 0-1 score of placement quality
    risk_score: float  # 0-1 score of shot risk (net/out probability proxy)
    overall_score: float  # Combined effectiveness score


@dataclass
class RallyState:
    """State of a rally at a given moment."""

    hitter: Player
    receiver: Player
    ball: BallState
    court: Court
    shot_count: int = 0
    is_serve: bool = False


@dataclass
class RallyResult:
    """Result of a simulated rally."""

    shots: list[ShotEvaluation]
    winner: str  # Name of the player who won the point
    reason: ShotOutcome  # Why the point ended
    total_shots: int


def evaluate_shot(
    origin: Point3D,
    params: ShotParameters,
    court: Court,
    opponent: Player,
) -> ShotEvaluation:
    """Evaluate the effectiveness of a shot.

    Simulates the trajectory and determines:
    - Whether the shot is in/out/net
    - How much time pressure it puts on the opponent
    - A quality score for the shot
    """
    # Estimate launch angle if not specified
    angle = params.launch_angle
    if angle <= 0:
        estimated = estimate_launch_angle(origin, params.target, params.speed, court)
        angle = estimated if estimated is not None else math.radians(10)

    velocity = compute_velocity_vector(origin, params.target, params.speed, angle)
    initial = BallState(position=origin, velocity=velocity)
    trajectory = simulate_trajectory(initial, court, max_bounces=2)

    outcome = trajectory.outcome

    # Compute opponent's challenge
    if trajectory.landing_position is not None:
        opponent_distance = opponent.distance_to(trajectory.landing_position)
        time_to_reach = opponent.time_to_reach(trajectory.landing_position)
        opponent_can_reach = opponent.can_reach(trajectory.landing_position, trajectory.flight_time)
        time_pressure = max(0.0, time_to_reach - trajectory.flight_time)
    else:
        opponent_distance = 0.0
        time_to_reach = 0.0
        opponent_can_reach = True
        time_pressure = 0.0

    # Placement score: reward shots near lines and corners
    placement_score = _compute_placement_score(trajectory.landing_position, court)

    # Risk score: penalize shots close to lines, net, etc.
    risk_score = _compute_risk_score(trajectory, court)

    # Overall score
    if outcome == ShotOutcome.NET or outcome in (
        ShotOutcome.OUT_LONG,
        ShotOutcome.OUT_WIDE,
        ShotOutcome.OUT_LONG_AND_WIDE,
    ):
        overall_score = 0.0
    elif not opponent_can_reach:
        overall_score = 1.0  # Winner
    else:
        # Weighted combination
        overall_score = (
            0.4 * placement_score
            + 0.3 * min(time_pressure / 2.0, 1.0)
            + 0.2 * (opponent_distance / 15.0)
            + 0.1 * (1.0 - risk_score)
        )
        overall_score = max(0.0, min(1.0, overall_score))

    return ShotEvaluation(
        trajectory=trajectory,
        outcome=outcome,
        time_pressure=time_pressure,
        opponent_distance=opponent_distance,
        opponent_can_reach=opponent_can_reach,
        placement_score=placement_score,
        risk_score=risk_score,
        overall_score=overall_score,
    )


def find_best_shot(
    origin: Point3D,
    court: Court,
    hitter: Player,
    opponent: Player,
    target_side: str = "far",
    n_candidates: int = 20,
    speed_range: tuple[float, float] = (20.0, 45.0),
) -> tuple[ShotParameters, ShotEvaluation]:
    """Find the best shot by evaluating multiple candidates.

    Generates candidate shots across the target court half and evaluates each.

    Args:
        origin: Where the ball is being struck from.
        court: Court model.
        hitter: Player hitting the shot.
        opponent: Opposing player.
        target_side: 'far' (y>0) or 'near' (y<0) - which side to target.
        n_candidates: Number of candidate shots to evaluate.
        speed_range: (min_speed, max_speed) in m/s.

    Returns:
        Tuple of (best ShotParameters, best ShotEvaluation).
    """
    best_params: ShotParameters | None = None
    best_eval: ShotEvaluation | None = None

    hw = court.half_width
    hl = court.dims.half_length

    # Generate target grid
    x_positions = [
        -hw * 0.9,
        -hw * 0.5,
        0.0,
        hw * 0.5,
        hw * 0.9,
    ]

    if target_side == "far":
        y_positions = [hl * 0.3, hl * 0.6, hl * 0.85, hl * 0.95]
    else:
        y_positions = [-hl * 0.3, -hl * 0.6, -hl * 0.85, -hl * 0.95]

    speeds = [
        speed_range[0],
        (speed_range[0] + speed_range[1]) / 2,
        speed_range[1],
    ]

    for x in x_positions:
        for y in y_positions:
            for speed in speeds:
                target = Point2D(x, y)
                params = ShotParameters(target=target, speed=speed, launch_angle=0.0)
                evaluation = evaluate_shot(origin, params, court, opponent)

                if best_eval is None or evaluation.overall_score > best_eval.overall_score:
                    best_params = params
                    best_eval = evaluation

    assert best_params is not None
    assert best_eval is not None
    return best_params, best_eval


def simulate_rally(
    state: RallyState,
    max_shots: int = 50,
) -> RallyResult:
    """Simulate a rally by alternating shots between players.

    Each player hits the best available shot to the opponent's side.

    Args:
        state: Initial rally state.
        max_shots: Maximum shots before declaring a stalemate.

    Returns:
        RallyResult with all shots and the outcome.
    """
    shots: list[ShotEvaluation] = []
    hitter = state.hitter
    receiver = state.receiver
    court = state.court

    # Initial ball position
    hit_height = 1.0  # meters (typical contact height)

    for shot_num in range(max_shots):
        origin = Point3D(hitter.position.x, hitter.position.y, hit_height)
        target_side = "far" if hitter.side == "near" else "near"

        best_params, evaluation = find_best_shot(
            origin=origin,
            court=court,
            hitter=hitter,
            opponent=receiver,
            target_side=target_side,
        )

        shots.append(evaluation)

        # Check outcome
        if evaluation.outcome == ShotOutcome.NET:
            return RallyResult(
                shots=shots,
                winner=receiver.name,
                reason=ShotOutcome.NET,
                total_shots=shot_num + 1,
            )

        if evaluation.outcome in (
            ShotOutcome.OUT_LONG,
            ShotOutcome.OUT_WIDE,
            ShotOutcome.OUT_LONG_AND_WIDE,
        ):
            return RallyResult(
                shots=shots,
                winner=receiver.name,
                reason=evaluation.outcome,
                total_shots=shot_num + 1,
            )

        if not evaluation.opponent_can_reach:
            return RallyResult(
                shots=shots,
                winner=hitter.name,
                reason=ShotOutcome.WINNER,
                total_shots=shot_num + 1,
            )

        # Opponent reaches the ball - move them to landing position
        if evaluation.trajectory.landing_position is not None:
            landing = evaluation.trajectory.landing_position
            receiver = Player(
                name=receiver.name,
                position=Point2D(landing.x, landing.y),
                side=receiver.side,
                attributes=receiver.attributes,
                velocity=(0.0, 0.0),
                recovery_timer=receiver.attributes.recovery_time,
            )

        # Swap roles
        hitter, receiver = receiver, hitter

    # Stalemate
    return RallyResult(
        shots=shots,
        winner="draw",
        reason=ShotOutcome.IN_PLAY,
        total_shots=max_shots,
    )


def _compute_placement_score(landing: Point2D | None, court: Court) -> float:
    """Score shot placement (0-1). Higher = better placement.

    Rewards:
    - Shots close to sidelines (pulling opponent wide)
    - Shots close to baseline (deep)
    - Shots into corners
    """
    if landing is None:
        return 0.0

    hw = court.half_width
    hl = court.dims.half_length

    # Width score: closer to sideline = better
    width_ratio = abs(landing.x) / hw
    width_score = width_ratio**0.5  # Square root to boost moderate width

    # Depth score: closer to baseline = better
    depth_ratio = abs(landing.y) / hl
    depth_score = depth_ratio**2  # Quadratic to heavily reward deep shots

    # Corner bonus
    corner_score = width_ratio * depth_ratio

    return min(1.0, 0.3 * width_score + 0.4 * depth_score + 0.3 * corner_score)


def _compute_risk_score(trajectory: TrajectoryResult, court: Court) -> float:
    """Score shot risk (0-1). Higher = riskier.

    Penalizes:
    - Low net clearance
    - Landing close to lines
    """
    risk = 0.0

    # Net clearance risk
    if trajectory.net_clearance is not None:
        if trajectory.net_clearance < 0.1:
            risk += 0.5
        elif trajectory.net_clearance < 0.3:
            risk += 0.3
        elif trajectory.net_clearance < 0.5:
            risk += 0.1

    # Line proximity risk (closer to line = riskier)
    if trajectory.landing_position is not None:
        hw = court.half_width
        hl = court.dims.half_length
        x_margin = hw - abs(trajectory.landing_position.x)
        y_margin = hl - abs(trajectory.landing_position.y)
        min_margin = min(x_margin, y_margin)

        if min_margin < 0.1:
            risk += 0.4
        elif min_margin < 0.3:
            risk += 0.2
        elif min_margin < 0.5:
            risk += 0.1

    return min(1.0, risk)
