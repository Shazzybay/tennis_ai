"""Ball physics model with gravity, air drag, bounce, and net interaction.

Simulates a tennis ball trajectory in 3D space using step-based integration.

Physical constants for a standard tennis ball:
- Mass: 0.057 kg
- Diameter: 0.067 m
- Cd (drag coefficient): ~0.55
- Air density: 1.21 kg/m^3
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from tennis_ai.court import Court, Point2D, Point3D

# Physical constants
GRAVITY = 9.81  # m/s^2
BALL_MASS = 0.057  # kg
BALL_RADIUS = 0.0335  # m
BALL_CROSS_SECTION = math.pi * BALL_RADIUS**2  # m^2
AIR_DENSITY = 1.21  # kg/m^3
DRAG_COEFFICIENT = 0.55


class ShotOutcome(Enum):
    """Possible outcomes of a shot."""

    IN_PLAY = "in_play"  # Ball bounced in bounds, rally continues
    WINNER = "winner"  # Ball landed in bounds, opponent couldn't reach
    NET = "net"  # Ball hit the net
    OUT_LONG = "out_long"  # Ball landed beyond baseline
    OUT_WIDE = "out_wide"  # Ball landed beyond sideline
    OUT_LONG_AND_WIDE = "out_long_and_wide"
    FAULT = "fault"  # Service fault (out of service box)


@dataclass
class BallState:
    """Instantaneous state of the ball."""

    position: Point3D
    velocity: Point3D  # (vx, vy, vz) in m/s
    time: float = 0.0
    has_bounced: bool = False
    bounce_count: int = 0

    @property
    def speed(self) -> float:
        """Ball speed magnitude in m/s."""
        return math.sqrt(self.velocity.x**2 + self.velocity.y**2 + self.velocity.z**2)

    @property
    def ground_position(self) -> Point2D:
        """Project ball position onto the court surface."""
        return Point2D(self.position.x, self.position.y)


@dataclass
class TrajectoryResult:
    """Result of simulating a ball trajectory."""

    states: list[BallState]
    outcome: ShotOutcome
    landing_position: Point2D | None  # Where the ball lands (first bounce)
    flight_time: float  # Time from launch to first bounce/net
    net_clearance: float | None  # Height above net when crossing net line


def compute_drag_acceleration(velocity: Point3D) -> Point3D:
    """Compute deceleration due to air drag on the ball.

    F_drag = 0.5 * Cd * rho * A * v^2, opposite to velocity direction.
    a_drag = F_drag / m
    """
    speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
    if speed < 1e-6:
        return Point3D(0.0, 0.0, 0.0)

    drag_magnitude = (
        0.5 * DRAG_COEFFICIENT * AIR_DENSITY * BALL_CROSS_SECTION * speed**2
    ) / BALL_MASS

    # Opposite to velocity direction
    return Point3D(
        -drag_magnitude * velocity.x / speed,
        -drag_magnitude * velocity.y / speed,
        -drag_magnitude * velocity.z / speed,
    )


def step_ball(state: BallState, dt: float) -> BallState:
    """Advance ball state by dt seconds using Euler integration.

    Applies gravity and air drag.
    """
    drag = compute_drag_acceleration(state.velocity)

    # Acceleration: gravity + drag
    ax = drag.x
    ay = drag.y
    az = -GRAVITY + drag.z

    # Update velocity
    new_vx = state.velocity.x + ax * dt
    new_vy = state.velocity.y + ay * dt
    new_vz = state.velocity.z + az * dt

    # Update position
    new_x = state.position.x + state.velocity.x * dt + 0.5 * ax * dt**2
    new_y = state.position.y + state.velocity.y * dt + 0.5 * ay * dt**2
    new_z = state.position.z + state.velocity.z * dt + 0.5 * az * dt**2

    return BallState(
        position=Point3D(new_x, new_y, new_z),
        velocity=Point3D(new_vx, new_vy, new_vz),
        time=state.time + dt,
        has_bounced=state.has_bounced,
        bounce_count=state.bounce_count,
    )


def apply_bounce(state: BallState, court: Court) -> BallState:
    """Apply bounce physics when ball hits the ground (z <= 0).

    Returns a new BallState with reflected vertical velocity scaled by COR,
    and horizontal velocity reduced by friction.
    """
    cor = court.cor
    friction = court.friction

    # Reflect and damp vertical velocity
    new_vz = -state.velocity.z * cor

    # Reduce horizontal velocity by friction
    friction_factor = 1.0 - friction * 0.1  # Small friction effect
    new_vx = state.velocity.x * friction_factor
    new_vy = state.velocity.y * friction_factor

    return BallState(
        position=Point3D(state.position.x, state.position.y, max(state.position.z, 0.0)),
        velocity=Point3D(new_vx, new_vy, new_vz),
        time=state.time,
        has_bounced=True,
        bounce_count=state.bounce_count + 1,
    )


def check_net_crossing(prev: BallState, curr: BallState, court: Court) -> float | None:
    """Check if the ball crossed the net between two states.

    Returns the height at which the ball crosses the net, or None if no crossing.
    Net is at y=0.
    """
    if prev.position.y * curr.position.y > 0:
        # Both on same side, no crossing
        return None

    if abs(curr.position.y - prev.position.y) < 1e-9:
        return None

    # Interpolate to find state at y=0
    t_frac = -prev.position.y / (curr.position.y - prev.position.y)
    if t_frac < 0 or t_frac > 1:
        return None

    cross_z = prev.position.z + t_frac * (curr.position.z - prev.position.z)
    cross_x = prev.position.x + t_frac * (curr.position.x - prev.position.x)

    net_height = court.net_height_at(cross_x)

    # Return clearance (positive = over net, negative = hit net)
    return cross_z - net_height


def classify_landing(landing: Point2D, court: Court) -> ShotOutcome:
    """Classify where the ball landed."""
    in_x = abs(landing.x) <= court.half_width
    in_y = abs(landing.y) <= court.dims.half_length

    if in_x and in_y:
        return ShotOutcome.IN_PLAY
    elif not in_x and not in_y:
        return ShotOutcome.OUT_LONG_AND_WIDE
    elif not in_y:
        return ShotOutcome.OUT_LONG
    else:
        return ShotOutcome.OUT_WIDE


def simulate_trajectory(
    initial_state: BallState,
    court: Court,
    dt: float = 0.002,
    max_time: float = 5.0,
    max_bounces: int = 2,
    record_interval: int = 5,
) -> TrajectoryResult:
    """Simulate a ball trajectory from an initial state.

    Args:
        initial_state: Starting ball state with position and velocity.
        court: The court to simulate on.
        dt: Time step for integration (seconds).
        max_time: Maximum simulation time (seconds).
        max_bounces: Stop after this many bounces.
        record_interval: Record every Nth state (to reduce memory).

    Returns:
        TrajectoryResult with full trajectory and outcome.
    """
    states: list[BallState] = [initial_state]
    state = initial_state
    landing_position: Point2D | None = None
    net_clearance: float | None = None
    step = 0

    while state.time < max_time and state.bounce_count < max_bounces:
        prev = state
        state = step_ball(state, dt)
        step += 1

        # Check net crossing
        if net_clearance is None:
            clearance = check_net_crossing(prev, state, court)
            if clearance is not None:
                net_clearance = clearance
                if clearance < 0:
                    # Hit the net
                    states.append(state)
                    return TrajectoryResult(
                        states=states,
                        outcome=ShotOutcome.NET,
                        landing_position=None,
                        flight_time=state.time,
                        net_clearance=clearance,
                    )

        # Check ground contact
        if state.position.z <= 0 and prev.position.z > 0:
            # Interpolate to find exact landing time
            if abs(state.position.z - prev.position.z) > 1e-9:
                t_frac = prev.position.z / (prev.position.z - state.position.z)
                land_x = prev.position.x + t_frac * (state.position.x - prev.position.x)
                land_y = prev.position.y + t_frac * (state.position.y - prev.position.y)
            else:
                land_x = state.position.x
                land_y = state.position.y

            if landing_position is None:
                landing_position = Point2D(land_x, land_y)

            state = apply_bounce(state, court)
            states.append(state)

            # Check if landed out
            if state.bounce_count == 1:
                outcome = classify_landing(Point2D(land_x, land_y), court)
                if outcome != ShotOutcome.IN_PLAY:
                    return TrajectoryResult(
                        states=states,
                        outcome=outcome,
                        landing_position=landing_position,
                        flight_time=state.time,
                        net_clearance=net_clearance,
                    )
            continue

        # Record state periodically
        if step % record_interval == 0:
            states.append(state)

    # If we get here, ball is in play (bounced in bounds and potentially reachable)
    states.append(state)
    outcome = ShotOutcome.IN_PLAY if landing_position else ShotOutcome.IN_PLAY

    return TrajectoryResult(
        states=states,
        outcome=classify_landing(landing_position, court)
        if landing_position
        else ShotOutcome.IN_PLAY,
        landing_position=landing_position,
        flight_time=state.time,
        net_clearance=net_clearance,
    )
