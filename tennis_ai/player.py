"""Player model with position, movement, and reach constraints.

Models a tennis player's physical capabilities including:
- Court positioning
- Movement speed and acceleration
- Racket reach
- Recovery after shots
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from tennis_ai.court import Point2D


@dataclass
class PlayerAttributes:
    """Physical attributes that define a player's capabilities."""

    # Movement
    max_speed: float = 5.0  # m/s (top sprint speed)
    acceleration: float = 8.0  # m/s^2
    deceleration: float = 10.0  # m/s^2

    # Reach
    racket_reach: float = 1.5  # meters from body center
    lunge_reach: float = 2.2  # meters (maximum with a lunge/dive)

    # Shot power
    max_shot_speed: float = 55.0  # m/s (~200 km/h serve, ~125 km/h groundstroke)
    min_shot_speed: float = 10.0  # m/s (soft drop shot)

    # Recovery
    recovery_time: float = 0.3  # seconds after hitting before can move freely


@dataclass
class Player:
    """A tennis player on the court.

    Attributes:
        name: Player identifier.
        position: Current (x, y) position on court.
        side: Which side of the court the player is on ('near' = y<0, 'far' = y>0).
        attributes: Physical capabilities.
        velocity: Current movement velocity (vx, vy) in m/s.
        recovery_timer: Time remaining before player can move freely after a shot.
    """

    name: str
    position: Point2D = Point2D(0.0, -11.0)  # Default: near baseline center
    side: str = "near"  # 'near' (y<0) or 'far' (y>0)
    attributes: PlayerAttributes = field(default_factory=PlayerAttributes)
    velocity: tuple[float, float] = (0.0, 0.0)
    recovery_timer: float = 0.0

    def distance_to(self, target: Point2D) -> float:
        """Euclidean distance from player to a target point."""
        dx = target.x - self.position.x
        dy = target.y - self.position.y
        return math.sqrt(dx * dx + dy * dy)

    def can_reach(self, target: Point2D, time_available: float) -> bool:
        """Determine if the player can reach a target point in the given time.

        Uses a simplified movement model:
        - If within racket reach, can hit immediately.
        - Otherwise, computes time to reach = distance / effective_speed.
        - Accounts for acceleration phase.
        """
        dist = self.distance_to(target)

        # Within standing reach
        if dist <= self.attributes.racket_reach:
            return True

        # Within lunge reach (costs more recovery time)
        if dist <= self.attributes.lunge_reach and time_available >= 0.1:
            return True

        # Need to move: compute time to cover distance
        move_dist = dist - self.attributes.racket_reach
        time_needed = self._time_to_cover(move_dist)

        return time_needed <= time_available

    def time_to_reach(self, target: Point2D) -> float:
        """Compute time in seconds to reach a target point.

        Returns 0.0 if already within racket reach.
        """
        dist = self.distance_to(target)

        if dist <= self.attributes.racket_reach:
            return 0.0

        move_dist = dist - self.attributes.racket_reach
        return self._time_to_cover(move_dist) + self.recovery_timer

    def _time_to_cover(self, distance: float) -> float:
        """Time to cover a distance from rest, given acceleration and max speed.

        Uses kinematic equations:
        - Phase 1: Accelerate from current speed to max speed
        - Phase 2: Cruise at max speed
        """
        if distance <= 0:
            return 0.0

        a = self.attributes.acceleration
        v_max = self.attributes.max_speed

        # Current speed magnitude
        v0 = math.sqrt(self.velocity[0] ** 2 + self.velocity[1] ** 2)

        # Distance covered during acceleration to max speed
        if v0 < v_max:
            t_accel = (v_max - v0) / a
            d_accel = v0 * t_accel + 0.5 * a * t_accel**2

            if d_accel >= distance:
                # Reach target before hitting max speed
                # d = v0*t + 0.5*a*t^2 => solve quadratic
                # 0.5*a*t^2 + v0*t - d = 0
                discriminant = v0**2 + 2 * a * distance
                return (-v0 + math.sqrt(discriminant)) / a
            else:
                # Accelerate then cruise
                remaining = distance - d_accel
                return t_accel + remaining / v_max
        else:
            # Already at or above max speed, just cruise
            return distance / v_max

    def move_toward(self, target: Point2D, dt: float) -> Player:
        """Return a new Player moved toward the target by dt seconds.

        Does not overshoot the target.
        """
        if self.recovery_timer > 0:
            remaining = max(0.0, self.recovery_timer - dt)
            dt_move = max(0.0, dt - self.recovery_timer)
            if dt_move <= 0:
                return Player(
                    name=self.name,
                    position=self.position,
                    side=self.side,
                    attributes=self.attributes,
                    velocity=self.velocity,
                    recovery_timer=remaining,
                )
            dt = dt_move

        dist = self.distance_to(target)
        if dist <= 0.01:
            return Player(
                name=self.name,
                position=target,
                side=self.side,
                attributes=self.attributes,
                velocity=(0.0, 0.0),
                recovery_timer=0.0,
            )

        # Direction
        dx = target.x - self.position.x
        dy = target.y - self.position.y
        dir_x = dx / dist
        dir_y = dy / dist

        # Accelerate
        v0 = math.sqrt(self.velocity[0] ** 2 + self.velocity[1] ** 2)
        v_new = min(v0 + self.attributes.acceleration * dt, self.attributes.max_speed)
        v_avg = (v0 + v_new) / 2.0

        move_dist = min(v_avg * dt, dist)

        new_x = self.position.x + dir_x * move_dist
        new_y = self.position.y + dir_y * move_dist

        return Player(
            name=self.name,
            position=Point2D(new_x, new_y),
            side=self.side,
            attributes=self.attributes,
            velocity=(dir_x * v_new, dir_y * v_new),
            recovery_timer=0.0,
        )

    def after_shot(self) -> Player:
        """Return a new Player in recovery state after hitting a shot."""
        return Player(
            name=self.name,
            position=self.position,
            side=self.side,
            attributes=self.attributes,
            velocity=(0.0, 0.0),
            recovery_timer=self.attributes.recovery_time,
        )

    def ideal_recovery_position(self) -> Point2D:
        """Return the ideal recovery position (center of baseline on player's side)."""
        if self.side == "near":
            return Point2D(0.0, -11.0)
        return Point2D(0.0, 11.0)
