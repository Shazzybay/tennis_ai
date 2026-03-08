"""Tennis court geometry model.

Standard tennis court dimensions (ITF regulations):
- Court length: 23.77 m (78 ft)
- Singles width: 8.23 m (27 ft)
- Doubles width: 10.97 m (36 ft)
- Service box depth: 6.40 m (21 ft) from net
- Net height center: 0.914 m (3 ft)
- Net height posts: 1.07 m (3 ft 6 in)

Coordinate system:
- Origin at center of court (net line center)
- X-axis: across width (positive = right when facing from near baseline)
- Y-axis: along length (positive = far side, negative = near side)
- Z-axis: upward
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


class CourtSurface(Enum):
    """Court surface types with associated bounce characteristics."""

    HARD = "hard"
    CLAY = "clay"
    GRASS = "grass"


# Coefficient of restitution (COR) and friction for each surface
SURFACE_PROPERTIES: dict[CourtSurface, dict[str, float]] = {
    CourtSurface.HARD: {"cor": 0.75, "friction": 0.60},
    CourtSurface.CLAY: {"cor": 0.70, "friction": 0.80},
    CourtSurface.GRASS: {"cor": 0.68, "friction": 0.40},
}


class Point2D(NamedTuple):
    """A 2D point on the court surface (x, y)."""

    x: float
    y: float


class Point3D(NamedTuple):
    """A 3D point in space (x, y, z)."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class CourtDimensions:
    """Standard tennis court dimensions in meters."""

    # Full court
    length: float = 23.77
    singles_width: float = 8.23
    doubles_width: float = 10.97

    # Service box
    service_box_depth: float = 6.40

    # Net
    net_height_center: float = 0.914
    net_height_post: float = 1.07

    # Derived half-dimensions (from center origin)
    @property
    def half_length(self) -> float:
        return self.length / 2.0

    @property
    def half_singles_width(self) -> float:
        return self.singles_width / 2.0

    @property
    def half_doubles_width(self) -> float:
        return self.doubles_width / 2.0


# Singleton default dimensions
COURT_DIMS = CourtDimensions()


@dataclass
class Court:
    """Tennis court model with geometry and surface properties.

    The court uses a coordinate system with origin at the center of the net line:
    - X-axis: across width
    - Y-axis: along length (positive = far side)
    - Z-axis: upward
    """

    surface: CourtSurface = CourtSurface.HARD
    dims: CourtDimensions = COURT_DIMS
    is_doubles: bool = False

    @property
    def cor(self) -> float:
        """Coefficient of restitution for the court surface."""
        return SURFACE_PROPERTIES[self.surface]["cor"]

    @property
    def friction(self) -> float:
        """Surface friction coefficient."""
        return SURFACE_PROPERTIES[self.surface]["friction"]

    @property
    def half_width(self) -> float:
        """Half the relevant court width (singles or doubles)."""
        if self.is_doubles:
            return self.dims.half_doubles_width
        return self.dims.half_singles_width

    # --- Key court lines as Y-coordinates ---

    @property
    def near_baseline_y(self) -> float:
        return -self.dims.half_length

    @property
    def far_baseline_y(self) -> float:
        return self.dims.half_length

    @property
    def near_service_line_y(self) -> float:
        return -self.dims.service_box_depth

    @property
    def far_service_line_y(self) -> float:
        return self.dims.service_box_depth

    @property
    def net_y(self) -> float:
        return 0.0

    # --- Boundary checks ---

    def is_in_bounds(self, point: Point2D) -> bool:
        """Check if a point is within the court boundaries."""
        return abs(point.x) <= self.half_width and abs(point.y) <= self.dims.half_length

    def is_in_near_court(self, point: Point2D) -> bool:
        """Check if a point is in the near half (y < 0)."""
        return abs(point.x) <= self.half_width and self.near_baseline_y <= point.y <= 0.0

    def is_in_far_court(self, point: Point2D) -> bool:
        """Check if a point is in the far half (y > 0)."""
        return abs(point.x) <= self.half_width and 0.0 <= point.y <= self.far_baseline_y

    def is_in_service_box(self, point: Point2D, near_side: bool, deuce_side: bool) -> bool:
        """Check if a point is within a specific service box.

        Args:
            point: The 2D court position.
            near_side: True for the near side (y < 0), False for far side.
            deuce_side: True for the deuce (right) court, False for ad (left) court.
                        'Right' means positive X when viewed from near baseline.
        """
        half_sw = self.dims.half_singles_width
        if near_side:
            y_ok = -self.dims.service_box_depth <= point.y <= 0.0
        else:
            y_ok = 0.0 <= point.y <= self.dims.service_box_depth

        if deuce_side:
            x_ok = 0.0 <= point.x <= half_sw
        else:
            x_ok = -half_sw <= point.x <= 0.0

        return x_ok and y_ok

    def net_height_at(self, x: float) -> float:
        """Compute net height at a given x-position (interpolated from center to post).

        The net is lowest at the center (0.914m) and highest at the posts (1.07m).
        Net width spans the full doubles width.
        """
        post_x = self.dims.half_doubles_width
        t = min(abs(x) / post_x, 1.0)  # 0 at center, 1 at posts
        return self.dims.net_height_center + t * (
            self.dims.net_height_post - self.dims.net_height_center
        )

    def get_court_lines(self) -> dict[str, list[tuple[Point2D, Point2D]]]:
        """Return all court lines as segments for visualization.

        Returns a dict mapping line category to a list of (start, end) point pairs.
        """
        hw_s = self.dims.half_singles_width
        hw_d = self.dims.half_doubles_width
        hl = self.dims.half_length
        sd = self.dims.service_box_depth

        lines: dict[str, list[tuple[Point2D, Point2D]]] = {
            "baselines": [
                (Point2D(-hw_d, -hl), Point2D(hw_d, -hl)),
                (Point2D(-hw_d, hl), Point2D(hw_d, hl)),
            ],
            "singles_sidelines": [
                (Point2D(-hw_s, -hl), Point2D(-hw_s, hl)),
                (Point2D(hw_s, -hl), Point2D(hw_s, hl)),
            ],
            "doubles_sidelines": [
                (Point2D(-hw_d, -hl), Point2D(-hw_d, hl)),
                (Point2D(hw_d, -hl), Point2D(hw_d, hl)),
            ],
            "service_lines": [
                (Point2D(-hw_s, -sd), Point2D(hw_s, -sd)),
                (Point2D(-hw_s, sd), Point2D(hw_s, sd)),
            ],
            "center_service_line": [
                (Point2D(0.0, -sd), Point2D(0.0, 0.0)),
                (Point2D(0.0, 0.0), Point2D(0.0, sd)),
            ],
            "center_marks": [
                (Point2D(0.0, -hl), Point2D(0.0, -hl + 0.15)),
                (Point2D(0.0, hl), Point2D(0.0, hl - 0.15)),
            ],
            "net": [
                (Point2D(-hw_d, 0.0), Point2D(hw_d, 0.0)),
            ],
        }
        return lines
