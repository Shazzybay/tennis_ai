"""Shot representation and velocity computation.

Converts shot parameters (target, speed, launch angle) into a 3D velocity vector.
Provides utilities to find optimal launch parameters to hit a given target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tennis_ai.ball import BallState, simulate_trajectory
from tennis_ai.court import Court, Point2D, Point3D


@dataclass
class ShotParameters:
    """Parameters that define a shot.

    Attributes:
        target: Intended landing point (x, y) on the court.
        speed: Initial ball speed in m/s.
        launch_angle: Elevation angle in radians (0 = flat, pi/2 = straight up).
        spin: Top-spin (+) or back-spin (-) in rev/s (placeholder for future).
    """

    target: Point2D
    speed: float
    launch_angle: float
    spin: float = 0.0


def compute_velocity_vector(
    origin: Point3D,
    target: Point2D,
    speed: float,
    launch_angle: float,
) -> Point3D:
    """Compute the initial velocity vector for a shot.

    Given a 3D origin, a 2D target on the court surface, shot speed,
    and launch elevation angle, compute (vx, vy, vz).

    The horizontal direction is from origin to target (projected on XY plane).
    The vertical component is determined by the launch angle.

    Args:
        origin: 3D position where the ball is struck.
        target: 2D target point on the court surface.
        speed: Initial ball speed (m/s).
        launch_angle: Elevation angle in radians.

    Returns:
        3D velocity vector (vx, vy, vz).
    """
    # Horizontal direction
    dx = target.x - origin.x
    dy = target.y - origin.y
    horizontal_dist = math.sqrt(dx * dx + dy * dy)

    if horizontal_dist < 1e-6:
        # Target is directly below/above origin
        return Point3D(0.0, 0.0, speed * math.sin(launch_angle))

    # Normalize horizontal direction
    dir_x = dx / horizontal_dist
    dir_y = dy / horizontal_dist

    # Split speed into horizontal and vertical components
    v_horizontal = speed * math.cos(launch_angle)
    v_vertical = speed * math.sin(launch_angle)

    return Point3D(
        dir_x * v_horizontal,
        dir_y * v_horizontal,
        v_vertical,
    )


def estimate_launch_angle(
    origin: Point3D,
    target: Point2D,
    speed: float,
    court: Court,
    angle_min: float = math.radians(2),
    angle_max: float = math.radians(40),
    iterations: int = 30,
) -> float | None:
    """Estimate the optimal launch angle to hit a target using binary search.

    Simulates trajectories at different angles and finds the angle that
    lands the ball closest to the target.

    Args:
        origin: 3D position where ball is struck.
        target: Desired landing point on court surface.
        speed: Shot speed in m/s.
        court: Court model for simulation.
        angle_min: Minimum angle to search (radians).
        angle_max: Maximum angle to search (radians).
        iterations: Number of binary search iterations.

    Returns:
        Optimal launch angle in radians, or None if no valid angle found.
    """
    best_angle = None
    best_dist = float("inf")

    # Search using golden section / sampling
    n_samples = 20
    for i in range(n_samples):
        angle = angle_min + (angle_max - angle_min) * i / (n_samples - 1)
        vel = compute_velocity_vector(origin, target, speed, angle)
        initial = BallState(position=origin, velocity=vel)
        result = simulate_trajectory(initial, court, dt=0.005, max_bounces=1)

        if result.landing_position is not None:
            dx = result.landing_position.x - target.x
            dy = result.landing_position.y - target.y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < best_dist:
                best_dist = dist
                best_angle = angle

    if best_angle is None:
        return None

    # Refine with binary search around best angle
    low = max(angle_min, best_angle - (angle_max - angle_min) / n_samples)
    high = min(angle_max, best_angle + (angle_max - angle_min) / n_samples)

    for _ in range(iterations):
        mid1 = low + (high - low) / 3
        mid2 = high - (high - low) / 3

        d1 = _landing_distance(origin, target, speed, mid1, court)
        d2 = _landing_distance(origin, target, speed, mid2, court)

        if d1 < d2:
            high = mid2
        else:
            low = mid1

    final_angle = (low + high) / 2
    final_dist = _landing_distance(origin, target, speed, final_angle, court)

    # Accept if within 0.5m of target
    if final_dist < 0.5:
        return final_angle
    return best_angle  # Return best found even if not perfect


def _landing_distance(
    origin: Point3D,
    target: Point2D,
    speed: float,
    angle: float,
    court: Court,
) -> float:
    """Compute distance from landing position to target for a given angle."""
    vel = compute_velocity_vector(origin, target, speed, angle)
    initial = BallState(position=origin, velocity=vel)
    result = simulate_trajectory(initial, court, dt=0.005, max_bounces=1)

    if result.landing_position is None:
        return float("inf")

    dx = result.landing_position.x - target.x
    dy = result.landing_position.y - target.y
    return math.sqrt(dx * dx + dy * dy)


def make_shot(
    origin: Point3D,
    params: ShotParameters,
    court: Court,
) -> tuple[BallState, Point3D]:
    """Create a ball state from shot parameters.

    If launch_angle is provided, uses it directly.
    Otherwise, estimates the best angle to reach the target.

    Returns:
        Tuple of (initial BallState, velocity vector).
    """
    angle = params.launch_angle
    if angle <= 0:
        estimated = estimate_launch_angle(origin, params.target, params.speed, court)
        if estimated is not None:
            angle = estimated
        else:
            angle = math.radians(10)  # Fallback default

    velocity = compute_velocity_vector(origin, params.target, params.speed, angle)
    state = BallState(position=origin, velocity=velocity)
    return state, velocity
