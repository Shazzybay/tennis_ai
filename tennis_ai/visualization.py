"""Visualization module for tennis court, players, and ball trajectories.

Provides both 2D top-down and 3D views using matplotlib.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from tennis_ai.court import Court, Point2D

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    from tennis_ai.ball import TrajectoryResult
    from tennis_ai.player import Player


# Colors
COURT_GREEN = "#2d6a2d"
LINE_WHITE = "#ffffff"
NET_GRAY = "#cccccc"
BALL_YELLOW = "#ccff00"
PLAYER_NEAR_COLOR = "#ff4444"
PLAYER_FAR_COLOR = "#4444ff"
TRAJECTORY_COLOR = "#ff8800"
LANDING_COLOR = "#ff0000"


def draw_court_2d(
    court: Court,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (8, 14),
) -> tuple[Figure, Axes]:
    """Draw a 2D top-down view of the tennis court.

    Args:
        court: Court model to draw.
        ax: Existing axes to draw on. If None, creates new figure.
        figsize: Figure size if creating new figure.

    Returns:
        Tuple of (figure, axes).
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    # Court background
    hw_d = court.dims.half_doubles_width
    hl = court.dims.half_length
    court_rect = plt.Rectangle(
        (-hw_d - 1, -hl - 1),
        2 * (hw_d + 1),
        2 * (hl + 1),
        facecolor=COURT_GREEN,
        edgecolor="none",
    )
    ax.add_patch(court_rect)

    # Draw court lines
    lines = court.get_court_lines()
    for category, segments in lines.items():
        color = NET_GRAY if category == "net" else LINE_WHITE
        linewidth = 3 if category == "net" else 1.5

        for start, end in segments:
            ax.plot(
                [start.x, end.x],
                [start.y, end.y],
                color=color,
                linewidth=linewidth,
                solid_capstyle="round",
            )

    # Set axes
    margin = 2.0
    ax.set_xlim(-hw_d - margin, hw_d + margin)
    ax.set_ylim(-hl - margin, hl + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_title("Tennis Court - Top View")

    return fig, ax


def draw_players_2d(
    players: list[Player],
    ax: Axes,
    show_reach: bool = False,
) -> None:
    """Draw player positions on a 2D court view.

    Args:
        players: List of players to draw.
        ax: Axes to draw on.
        show_reach: If True, draw reach radius circle.
    """
    for player in players:
        color = PLAYER_NEAR_COLOR if player.side == "near" else PLAYER_FAR_COLOR

        ax.plot(
            player.position.x,
            player.position.y,
            "o",
            color=color,
            markersize=10,
            zorder=5,
        )
        ax.annotate(
            player.name,
            (player.position.x, player.position.y),
            textcoords="offset points",
            xytext=(10, 10),
            fontsize=9,
            color="white",
            fontweight="bold",
        )

        if show_reach:
            reach_circle = Circle(
                (player.position.x, player.position.y),
                player.attributes.racket_reach,
                fill=False,
                edgecolor=color,
                linestyle="--",
                alpha=0.5,
            )
            ax.add_patch(reach_circle)


def draw_trajectory_2d(
    trajectory: TrajectoryResult,
    ax: Axes,
    color: str = TRAJECTORY_COLOR,
    label: str | None = None,
) -> None:
    """Draw a ball trajectory on a 2D court view (top-down projection).

    Args:
        trajectory: The trajectory result to draw.
        ax: Axes to draw on.
        color: Line color.
        label: Optional label for the trajectory.
    """
    xs = [s.position.x for s in trajectory.states]
    ys = [s.position.y for s in trajectory.states]

    ax.plot(xs, ys, color=color, linewidth=2, alpha=0.8, label=label, zorder=4)

    # Mark landing position
    if trajectory.landing_position is not None:
        ax.plot(
            trajectory.landing_position.x,
            trajectory.landing_position.y,
            "x",
            color=LANDING_COLOR,
            markersize=12,
            markeredgewidth=2,
            zorder=6,
        )

    # Mark start position
    if trajectory.states:
        ax.plot(
            trajectory.states[0].position.x,
            trajectory.states[0].position.y,
            "o",
            color=BALL_YELLOW,
            markersize=6,
            zorder=6,
        )


def draw_court_3d(
    court: Court,
    ax: Axes3D | None = None,
    figsize: tuple[float, float] = (12, 10),
) -> tuple[Figure, Axes3D]:
    """Draw a 3D view of the tennis court.

    Args:
        court: Court model to draw.
        ax: Existing 3D axes. If None, creates new figure.
        figsize: Figure size if creating new figure.

    Returns:
        Tuple of (figure, 3D axes).
    """
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    hw_d = court.dims.half_doubles_width
    hl = court.dims.half_length

    # Court surface
    court_x = np.array([-hw_d, hw_d, hw_d, -hw_d, -hw_d])
    court_y = np.array([-hl, -hl, hl, hl, -hl])
    court_z = np.zeros(5)
    ax.plot(court_x, court_y, court_z, color=LINE_WHITE, linewidth=1)

    # Draw court lines on ground
    lines = court.get_court_lines()
    for category, segments in lines.items():
        color = NET_GRAY if category == "net" else LINE_WHITE
        linewidth = 2 if category == "net" else 1

        for start, end in segments:
            ax.plot(
                [start.x, end.x],
                [start.y, end.y],
                [0, 0],
                color=color,
                linewidth=linewidth,
            )

    # Draw net as a vertical surface
    net_x = np.linspace(-hw_d, hw_d, 50)
    net_y = np.zeros(50)
    net_z_top = np.array([court.net_height_at(x) for x in net_x])

    ax.plot(net_x, net_y, net_z_top, color=NET_GRAY, linewidth=2)
    ax.plot(net_x, net_y, np.zeros(50), color=NET_GRAY, linewidth=1, alpha=0.5)

    # Net posts
    for x_post in [-hw_d, hw_d]:
        ax.plot(
            [x_post, x_post],
            [0, 0],
            [0, court.dims.net_height_post],
            color=NET_GRAY,
            linewidth=2,
        )

    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_zlabel("Z (meters)")
    ax.set_title("Tennis Court - 3D View")

    # Set viewing angle
    ax.view_init(elev=25, azim=-60)

    return fig, ax


def draw_trajectory_3d(
    trajectory: TrajectoryResult,
    ax: Axes3D,
    color: str = TRAJECTORY_COLOR,
    label: str | None = None,
) -> None:
    """Draw a ball trajectory in 3D.

    Args:
        trajectory: The trajectory result to draw.
        ax: 3D axes to draw on.
        color: Line color.
        label: Optional label.
    """
    xs = [s.position.x for s in trajectory.states]
    ys = [s.position.y for s in trajectory.states]
    zs = [s.position.z for s in trajectory.states]

    ax.plot(xs, ys, zs, color=color, linewidth=2, alpha=0.8, label=label)

    # Shadow on ground
    ax.plot(xs, ys, [0] * len(xs), color="gray", linewidth=1, alpha=0.3)

    # Mark landing
    if trajectory.landing_position is not None:
        ax.scatter(
            [trajectory.landing_position.x],
            [trajectory.landing_position.y],
            [0],
            color=LANDING_COLOR,
            marker="x",
            s=100,
            zorder=6,
        )

    # Mark start
    if trajectory.states:
        ax.scatter(
            [trajectory.states[0].position.x],
            [trajectory.states[0].position.y],
            [trajectory.states[0].position.z],
            color=BALL_YELLOW,
            s=50,
            zorder=6,
        )


def draw_landing_marker(
    landing: Point2D,
    ax: Axes,
    color: str = LANDING_COLOR,
    label: str | None = None,
) -> None:
    """Draw a landing position marker on a 2D court.

    Args:
        landing: The landing position.
        ax: Axes to draw on.
        color: Marker color.
        label: Optional label.
    """
    ax.plot(
        landing.x,
        landing.y,
        "x",
        color=color,
        markersize=15,
        markeredgewidth=3,
        label=label,
        zorder=7,
    )


def create_shot_analysis_figure(
    court: Court,
    players: list[Player],
    trajectories: list[TrajectoryResult],
    title: str = "Shot Analysis",
) -> Figure:
    """Create a combined figure with 2D court view and trajectory analysis.

    Args:
        court: Court model.
        players: List of players.
        trajectories: List of trajectories to display.
        title: Figure title.

    Returns:
        Matplotlib Figure.
    """
    fig, (ax_2d, ax_height) = plt.subplots(1, 2, figsize=(16, 10))

    # Left: 2D court view
    draw_court_2d(court, ax=ax_2d)
    draw_players_2d(players, ax_2d, show_reach=True)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(trajectories), 1)))
    for i, traj in enumerate(trajectories):
        draw_trajectory_2d(traj, ax_2d, color=colors[i], label=f"Shot {i + 1}")

    if trajectories:
        ax_2d.legend(loc="upper right", fontsize=8)

    # Right: Height profile over time
    for i, traj in enumerate(trajectories):
        times = [s.time for s in traj.states]
        heights = [s.position.z for s in traj.states]
        ax_height.plot(times, heights, color=colors[i], label=f"Shot {i + 1}")

    ax_height.axhline(y=court.dims.net_height_center, color=NET_GRAY, linestyle="--", label="Net")
    ax_height.set_xlabel("Time (s)")
    ax_height.set_ylabel("Height (m)")
    ax_height.set_title("Ball Height Over Time")
    ax_height.legend(fontsize=8)
    ax_height.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig
