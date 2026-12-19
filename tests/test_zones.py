"""Region-of-interest parsing and containment.

``cv_params.gdino_rois`` was accepted by the API and never used, so every
detection anywhere in frame counted toward an event.
"""

from __future__ import annotations

import pytest

from cved.events.zones import Zone, ZoneSet

SHAPE = (480, 854)  # (height, width)


class TestParsing:
    def test_rectangle_becomes_four_vertices(self) -> None:
        zones = ZoneSet.from_rois([[10, 20, 110, 220]])
        assert len(zones) == 1
        assert zones.zones[0].points == ((10, 20), (110, 20), (110, 220), (10, 220))

    def test_rectangle_corners_may_be_given_in_any_order(self) -> None:
        normal = ZoneSet.from_rois([[10, 20, 110, 220]]).zones[0]
        flipped = ZoneSet.from_rois([[110, 220, 10, 20]]).zones[0]
        assert set(normal.points) == set(flipped.points)

    def test_explicit_polygon_is_preserved(self) -> None:
        zones = ZoneSet.from_rois([[[0, 0], [100, 0], [50, 90]]])
        assert zones.zones[0].points == ((0, 0), (100, 0), (50, 90))

    def test_flat_polygon_coordinates(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 100, 0, 50, 90]])
        assert zones.zones[0].points == ((0, 0), (100, 0), (50, 90))

    def test_flat_polygon_accepts_any_even_count_not_just_six(self) -> None:
        """A four-vertex quadrilateral given flat is eight numbers, not six."""
        zones = ZoneSet.from_rois([[0, 0, 100, 0, 120, 100, 20, 100]])
        assert len(zones) == 1
        assert zones.zones[0].points == ((0, 0), (100, 0), (120, 100), (20, 100))

    def test_normalised_coordinates_are_detected(self) -> None:
        zones = ZoneSet.from_rois([[0.0, 0.0, 0.5, 1.0]])
        assert zones.zones[0].normalised

    def test_absolute_coordinates_are_not_marked_normalised(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 400, 480]])
        assert not zones.zones[0].normalised

    def test_one_is_the_exact_normalisation_boundary(self) -> None:
        """The module documents ``<= 1.0`` as normalised; 1.0 is in, 1.5 is out.

        Getting this wrong is silent: a small absolute ROI would be rescaled to
        the frame and the zone would land somewhere else entirely.
        """
        assert ZoneSet.from_rois([[0.0, 0.0, 1.0, 1.0]]).zones[0].normalised
        assert not ZoneSet.from_rois([[0.0, 0.0, 1.5, 1.0]]).zones[0].normalised

    def test_several_zones_are_named_in_order(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 10, 10], [20, 20, 30, 30]])
        assert [zone.name for zone in zones.zones] == ["zone_1", "zone_2"]

    @pytest.mark.parametrize(
        "bad",
        [
            [],
            [[1, 2]],
            [[1, 2, 3]],
            ["nonsense"],
            [None],
            # An odd coordinate count has no last vertex. Pairing it off anyway
            # raises IndexError, which from_rois does not catch, so the whole
            # stream submission would fail on one malformed zone.
            [0, 0, 100, 0, 50, 90, 25],
            [0, 0, 100, 0, 50],
        ],
    )
    def test_malformed_rois_are_skipped_not_fatal(self, bad: list) -> None:
        """A bad ROI must never crash stream submission."""
        assert len(ZoneSet.from_rois([bad])) == 0

    def test_good_and_bad_rois_together(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 100, 100], [1, 2, 3]])
        assert len(zones) == 1

    @pytest.mark.parametrize("empty", [None, []])
    def test_no_rois_means_whole_frame(self, empty: object) -> None:
        zones = ZoneSet.from_rois(empty)  # type: ignore[arg-type]
        assert not zones
        assert zones.contains((5, 5), SHAPE)
        assert zones.contains((850, 475), SHAPE)


class TestContainment:
    def test_point_inside_and_outside_a_rectangle(self) -> None:
        zones = ZoneSet.from_rois([[100, 100, 300, 300]])
        assert zones.contains((200, 200), SHAPE)
        assert not zones.contains((50, 50), SHAPE)
        assert not zones.contains((400, 200), SHAPE)

    def test_boundary_counts_as_inside(self) -> None:
        zones = ZoneSet.from_rois([[100, 100, 300, 300]])
        assert zones.contains((100, 100), SHAPE)

    def test_normalised_zone_scales_to_the_frame(self) -> None:
        zones = ZoneSet.from_rois([[0.0, 0.0, 0.5, 1.0]])
        # Left half of an 854px-wide frame.
        assert zones.contains((200, 240), SHAPE)
        assert not zones.contains((700, 240), SHAPE)

    def test_union_of_several_zones(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 100, 100], [700, 300, 854, 480]])
        assert zones.contains((50, 50), SHAPE)
        assert zones.contains((800, 400), SHAPE)
        assert not zones.contains((400, 240), SHAPE)

    def test_which_names_the_matching_zone(self) -> None:
        zones = ZoneSet.from_rois([[0, 0, 100, 100], [700, 300, 854, 480]])
        assert zones.which((50, 50), SHAPE) == "zone_1"
        assert zones.which((800, 400), SHAPE) == "zone_2"
        assert zones.which((400, 240), SHAPE) is None

    def test_triangle_excludes_its_corner_region(self) -> None:
        zones = ZoneSet([Zone(name="wedge", points=((0, 0), (200, 0), (0, 200)))])
        assert zones.contains((20, 20), SHAPE)
        assert not zones.contains((180, 180), SHAPE)

    def test_degenerate_polygon_contains_nothing(self) -> None:
        zone = Zone(name="line", points=((0, 0), (100, 0)))
        # `is False`, not just falsy: Zone.contains is declared `-> bool` and
        # a None leaking out of the short-circuit would satisfy `not`.
        assert zone.contains((50, 0), SHAPE) is False

    def test_contains_returns_real_booleans(self) -> None:
        """The declared return type, pinned at both ends.

        A raw OpenCV distance would still read as truthy inside the polygon.
        """
        zone = Zone(name="box", points=((0, 0), (100, 0), (100, 100), (0, 100)))
        assert zone.contains((50, 50), SHAPE) is True
        assert zone.contains((500, 500), SHAPE) is False


def test_payload_round_trip() -> None:
    zones = ZoneSet.from_rois([[0, 0, 100, 100]])
    payload = zones.to_payload()
    assert payload == [
        {
            "name": "zone_1",
            "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
            "normalised": False,
        }
    ]
