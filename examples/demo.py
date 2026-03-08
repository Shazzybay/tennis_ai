#!/usr/bin/env python3
"""Demo script showcasing the tennis simulation engine.

Run from the project root:
    python -m examples.demo
    # or
    python examples/demo.py
"""

from __future__ import annotations

import math
import os
import sys

# Add project root to path if running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

from tennis_ai.ball import BallState, simulate_trajectory
from tennis_ai.court import Court, CourtSurface, Point2D, Point3D
from tennis_ai.player import Player
from tennis_ai.shot import ShotParameters, compute_velocity_vector, estimate_launch_angle
from tennis_ai.simulation import RallyState, evaluate_shot, find_best_shot, simulate_rally
from tennis_ai.visualization import (
    create_shot_analysis_figure,
    draw_court_2d,
    draw_court_3d,
    draw_players_2d,
    draw_trajectory_2d,
    draw_trajectory_3d,
)

matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt


def demo_court_visualization():
    """Demo 1: Draw the court with players."""
    print("=" * 60)
    print("Demo 1: Court Visualization")
    print("=" * 60)

    court = Court(surface=CourtSurface.HARD)
    player1 = Player(name="Player 1", position=Point2D(-2.0, -10.0), side="near")
    player2 = Player(name="Player 2", position=Point2D(1.0, 9.0), side="far")

    fig, ax = draw_court_2d(court)
    draw_players_2d([player1, player2], ax, show_reach=True)
    fig.savefig("demo_court.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_court.png")


def demo_single_shot():
    """Demo 2: Simulate and visualize a single shot."""
    print("\n" + "=" * 60)
    print("Demo 2: Single Shot Trajectory")
    print("=" * 60)

    court = Court()

    # Player hits from near baseline toward far corner
    origin = Point3D(0.0, -11.0, 1.0)
    target = Point2D(3.5, 10.0)
    speed = 30.0  # m/s

    # Find optimal launch angle
    angle = estimate_launch_angle(origin, target, speed, court)
    if angle is not None:
        print(f"  Estimated launch angle: {math.degrees(angle):.1f} degrees")
    else:
        angle = math.radians(10)
        print(f"  Using default angle: {math.degrees(angle):.1f} degrees")

    velocity = compute_velocity_vector(origin, target, speed, angle)
    print(f"  Velocity vector: ({velocity.x:.1f}, {velocity.y:.1f}, {velocity.z:.1f}) m/s")

    initial = BallState(position=origin, velocity=velocity)
    result = simulate_trajectory(initial, court)

    print(f"  Outcome: {result.outcome.value}")
    print(f"  Flight time: {result.flight_time:.3f}s")
    if result.landing_position:
        print(f"  Landing: ({result.landing_position.x:.2f}, {result.landing_position.y:.2f})")
    if result.net_clearance is not None:
        print(f"  Net clearance: {result.net_clearance:.3f}m")

    # 2D visualization
    player1 = Player(name="Hitter", position=Point2D(0.0, -11.0), side="near")
    player2 = Player(name="Receiver", position=Point2D(0.0, 10.0), side="far")

    fig, ax = draw_court_2d(court)
    draw_players_2d([player1, player2], ax)
    draw_trajectory_2d(result, ax, label="Cross-court forehand")
    ax.legend(loc="upper right")
    fig.savefig("demo_single_shot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_single_shot.png")

    # 3D visualization
    fig_3d, ax_3d = draw_court_3d(court)
    draw_trajectory_3d(result, ax_3d, label="Cross-court forehand")
    ax_3d.legend()
    fig_3d.savefig("demo_single_shot_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig_3d)
    print("  Saved: demo_single_shot_3d.png")


def demo_multiple_shots():
    """Demo 3: Compare multiple shot options."""
    print("\n" + "=" * 60)
    print("Demo 3: Multiple Shot Comparison")
    print("=" * 60)

    court = Court()
    origin = Point3D(-2.0, -10.0, 1.0)
    opponent = Player(name="Opponent", position=Point2D(1.0, 9.0), side="far")

    shots = [
        ("Cross-court deep", Point2D(3.5, 10.5), 32.0),
        ("Down-the-line", Point2D(-3.5, 10.0), 30.0),
        ("Short angle", Point2D(3.5, 4.0), 20.0),
        ("Center deep", Point2D(0.0, 11.0), 35.0),
    ]

    trajectories = []
    for name, target, speed in shots:
        angle = estimate_launch_angle(origin, target, speed, court)
        if angle is None:
            angle = math.radians(10)

        velocity = compute_velocity_vector(origin, target, speed, angle)
        initial = BallState(position=origin, velocity=velocity)
        result = simulate_trajectory(initial, court)
        trajectories.append(result)

        params = ShotParameters(target=target, speed=speed, launch_angle=angle)
        evaluation = evaluate_shot(origin, params, court, opponent)

        print(f"  {name}:")
        print(f"    Outcome: {result.outcome.value}")
        print(f"    Score: {evaluation.overall_score:.2f}")
        print(f"    Opponent can reach: {evaluation.opponent_can_reach}")
        if result.net_clearance is not None:
            print(f"    Net clearance: {result.net_clearance:.3f}m")

    # Combined visualization
    hitter = Player(name="Hitter", position=Point2D(-2.0, -10.0), side="near")
    fig = create_shot_analysis_figure(
        court, [hitter, opponent], trajectories, title="Shot Comparison"
    )
    fig.savefig("demo_shot_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_shot_comparison.png")


def demo_shot_evaluation():
    """Demo 4: Find the best shot in a given situation."""
    print("\n" + "=" * 60)
    print("Demo 4: Best Shot Finder")
    print("=" * 60)

    court = Court()
    hitter = Player(name="Hitter", position=Point2D(3.0, -9.0), side="near")
    opponent = Player(name="Opponent", position=Point2D(-2.0, 10.0), side="far")
    origin = Point3D(hitter.position.x, hitter.position.y, 1.0)

    print(f"  Hitter at: ({hitter.position.x}, {hitter.position.y})")
    print(f"  Opponent at: ({opponent.position.x}, {opponent.position.y})")

    best_params, best_eval = find_best_shot(
        origin=origin,
        court=court,
        hitter=hitter,
        opponent=opponent,
        target_side="far",
    )

    print(f"  Best target: ({best_params.target.x:.1f}, {best_params.target.y:.1f})")
    print(f"  Best speed: {best_params.speed:.1f} m/s")
    print(f"  Outcome: {best_eval.outcome.value}")
    print(f"  Overall score: {best_eval.overall_score:.2f}")
    print(f"  Placement score: {best_eval.placement_score:.2f}")
    print(f"  Risk score: {best_eval.risk_score:.2f}")
    print(f"  Opponent can reach: {best_eval.opponent_can_reach}")

    # Visualize best shot
    fig, ax = draw_court_2d(court)
    draw_players_2d([hitter, opponent], ax, show_reach=True)
    draw_trajectory_2d(best_eval.trajectory, ax, label="Best shot")
    ax.legend(loc="upper right")
    fig.savefig("demo_best_shot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_best_shot.png")


def demo_rally_simulation():
    """Demo 5: Simulate a full rally."""
    print("\n" + "=" * 60)
    print("Demo 5: Rally Simulation")
    print("=" * 60)

    court = Court()
    player1 = Player(name="Alice", position=Point2D(0.0, -11.0), side="near")
    player2 = Player(name="Bob", position=Point2D(0.0, 11.0), side="far")

    state = RallyState(
        hitter=player1,
        receiver=player2,
        ball=BallState(
            position=Point3D(0, -11, 1),
            velocity=Point3D(0, 0, 0),
        ),
        court=court,
    )

    result = simulate_rally(state, max_shots=15)

    print(f"  Rally length: {result.total_shots} shots")
    print(f"  Winner: {result.winner}")
    print(f"  Reason: {result.reason.value}")

    for i, shot in enumerate(result.shots):
        print(f"    Shot {i + 1}: {shot.outcome.value} (score: {shot.overall_score:.2f})")

    # Visualize all trajectories in the rally
    fig, ax = draw_court_2d(court)
    draw_players_2d([player1, player2], ax)
    for i, shot in enumerate(result.shots):
        draw_trajectory_2d(shot.trajectory, ax, label=f"Shot {i + 1}")
    if result.total_shots <= 8:
        ax.legend(loc="upper right", fontsize=7)
    ax.set_title(f"Rally: {result.winner} wins ({result.reason.value})")
    fig.savefig("demo_rally.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_rally.png")


def demo_surface_comparison():
    """Demo 6: Compare ball behavior on different surfaces."""
    print("\n" + "=" * 60)
    print("Demo 6: Surface Comparison")
    print("=" * 60)

    origin = Point3D(0.0, -11.0, 1.0)
    target = Point2D(0.0, 8.0)
    speed = 28.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    surfaces = [CourtSurface.HARD, CourtSurface.CLAY, CourtSurface.GRASS]

    for ax_plot, surface in zip(axes, surfaces):
        court = Court(surface=surface)
        angle = estimate_launch_angle(origin, target, speed, court)
        if angle is None:
            angle = math.radians(10)

        velocity = compute_velocity_vector(origin, target, speed, angle)
        initial = BallState(position=origin, velocity=velocity)
        result = simulate_trajectory(initial, court, max_bounces=3)

        draw_court_2d(court, ax=ax_plot, figsize=(6, 10))
        draw_trajectory_2d(result, ax_plot)
        ax_plot.set_title(f"{surface.value.title()} (COR={court.cor})")

        print(f"  {surface.value.title()}:")
        print(f"    Outcome: {result.outcome.value}")
        if result.net_clearance is not None:
            print(f"    Net clearance: {result.net_clearance:.3f}m")
        if result.landing_position:
            lp = result.landing_position
            print(f"    Landing: ({lp.x:.2f}, {lp.y:.2f})")

    fig.suptitle("Surface Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig("demo_surfaces.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: demo_surfaces.png")


if __name__ == "__main__":
    print("Tennis AI - Simulation Demo")
    print("=" * 60)

    demo_court_visualization()
    demo_single_shot()
    demo_multiple_shots()
    demo_shot_evaluation()
    demo_rally_simulation()
    demo_surface_comparison()

    print("\n" + "=" * 60)
    print("All demos complete! Check the generated PNG files.")
    print("=" * 60)
