"""Tests for the court geometry model."""

from tennis_ai.court import Court, CourtDimensions, CourtSurface, Point2D


def test_court_dimensions_defaults():
    dims = CourtDimensions()
    assert dims.length == 23.77
    assert dims.singles_width == 8.23
    assert dims.doubles_width == 10.97
    assert abs(dims.half_length - 11.885) < 0.001
    assert abs(dims.half_singles_width - 4.115) < 0.001


def test_court_surface_properties():
    court = Court(surface=CourtSurface.HARD)
    assert court.cor == 0.75
    assert court.friction == 0.60

    clay = Court(surface=CourtSurface.CLAY)
    assert clay.cor == 0.70


def test_in_bounds():
    court = Court()
    # Center of court
    assert court.is_in_bounds(Point2D(0.0, 0.0))
    # Near baseline corner
    assert court.is_in_bounds(Point2D(4.0, -11.0))
    # Out wide
    assert not court.is_in_bounds(Point2D(5.0, 0.0))
    # Out long
    assert not court.is_in_bounds(Point2D(0.0, 12.5))


def test_in_near_court():
    court = Court()
    assert court.is_in_near_court(Point2D(0.0, -5.0))
    assert not court.is_in_near_court(Point2D(0.0, 5.0))


def test_in_far_court():
    court = Court()
    assert court.is_in_far_court(Point2D(0.0, 5.0))
    assert not court.is_in_far_court(Point2D(0.0, -5.0))


def test_service_box():
    court = Court()
    # Deuce box, far side
    assert court.is_in_service_box(Point2D(2.0, 3.0), near_side=False, deuce_side=True)
    # Ad box, far side
    assert court.is_in_service_box(Point2D(-2.0, 3.0), near_side=False, deuce_side=False)
    # Wrong box
    assert not court.is_in_service_box(Point2D(-2.0, 3.0), near_side=False, deuce_side=True)


def test_net_height():
    court = Court()
    # Center
    assert abs(court.net_height_at(0.0) - 0.914) < 0.001
    # Posts
    hw_d = court.dims.half_doubles_width
    assert abs(court.net_height_at(hw_d) - 1.07) < 0.001
    # Midway should be between
    mid_height = court.net_height_at(hw_d / 2)
    assert 0.914 < mid_height < 1.07


def test_doubles_court():
    court = Court(is_doubles=True)
    assert abs(court.half_width - court.dims.half_doubles_width) < 0.001
    # Wider point should be in bounds for doubles
    assert court.is_in_bounds(Point2D(5.0, 0.0))


def test_get_court_lines():
    court = Court()
    lines = court.get_court_lines()
    assert "baselines" in lines
    assert "singles_sidelines" in lines
    assert "net" in lines
    assert len(lines["baselines"]) == 2
    assert len(lines["net"]) == 1
