"""Tracker association, confirmation and dwell accounting."""

from __future__ import annotations

import numpy as np
import pytest

from cved.detect.base import Detection
from cved.track.tracker import IouTracker, TrackState, count_by_class, iou_matrix


def box(x: float, y: float, w: float = 50, h: float = 100) -> tuple[float, float, float, float]:
    return (x, y, x + w, y + h)


def detection(
    x: float, y: float, *, class_id: int = 0, class_name: str = "person", conf: float = 0.9
) -> Detection:
    return Detection(bbox=box(x, y), confidence=conf, class_id=class_id, class_name=class_name)


class TestIouMatrix:
    def test_identical_boxes_score_one(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0)

    def test_disjoint_boxes_score_zero(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        b = np.array([[100, 100, 110, 110]], dtype=np.float32)
        assert iou_matrix(a, b)[0, 0] == 0.0

    def test_half_overlap(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        b = np.array([[5, 0, 15, 10]], dtype=np.float32)
        # intersection 50, union 150
        assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3, abs=1e-5)

    def test_empty_inputs_are_safe(self) -> None:
        empty = np.zeros((0, 4), dtype=np.float32)
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        assert iou_matrix(empty, a).shape == (0, 1)
        assert iou_matrix(a, empty).shape == (1, 0)


class TestAssociation:
    def test_same_object_keeps_its_id_across_frames(self) -> None:
        tracker = IouTracker(min_hits=1)
        first = tracker.update([detection(100, 100)], timestamp=0.0)
        second = tracker.update([detection(106, 100)], timestamp=0.1)
        third = tracker.update([detection(112, 100)], timestamp=0.2)

        assert first[0].track_id == second[0].track_id == third[0].track_id

    def test_distinct_objects_get_distinct_ids(self) -> None:
        tracker = IouTracker(min_hits=1)
        results = tracker.update([detection(0, 0), detection(400, 0)], timestamp=0.0)
        assert results[0].track_id != results[1].track_id

    def test_class_aware_matching_prevents_identity_swap(self) -> None:
        """A person track must not absorb an overlapping car detection.

        This is the defect the previous tracker had: association used IoU alone,
        so overlapping objects of different classes exchanged identities.
        """
        tracker = IouTracker(min_hits=1, class_aware=True)
        person = tracker.update([detection(100, 100)], timestamp=0.0)[0]

        car = tracker.update([detection(102, 100, class_id=2, class_name="car")], timestamp=0.1)[0]

        assert car.track_id != person.track_id

    def test_class_unaware_mode_does_swap(self) -> None:
        """Confirms the guard above is actually doing the work."""
        tracker = IouTracker(min_hits=1, class_aware=False)
        person = tracker.update([detection(100, 100)], timestamp=0.0)[0]
        car = tracker.update([detection(102, 100, class_id=2, class_name="car")], timestamp=0.1)[0]
        assert car.track_id == person.track_id

    def test_association_is_deterministic(self) -> None:
        """Two identical runs must produce identical ids."""

        def run() -> list[int | None]:
            tracker = IouTracker(min_hits=1)
            ids: list[int | None] = []
            for step in range(5):
                results = tracker.update(
                    [detection(100 + step * 5, 100), detection(300 + step * 5, 100)],
                    timestamp=step * 0.1,
                )
                ids.extend(d.track_id for d in results)
            return ids

        assert run() == run()


class TestLifecycle:
    def test_track_is_tentative_until_min_hits(self) -> None:
        tracker = IouTracker(min_hits=3)
        tracker.update([detection(100, 100)], timestamp=0.0)
        assert tracker.tracks[0].state is TrackState.TENTATIVE
        assert tracker.confirmed_tracks == ()

        tracker.update([detection(103, 100)], timestamp=0.1)
        assert tracker.tracks[0].state is TrackState.TENTATIVE

        tracker.update([detection(106, 100)], timestamp=0.2)
        assert tracker.tracks[0].state is TrackState.CONFIRMED
        assert len(tracker.confirmed_tracks) == 1

    def test_min_hits_of_one_confirms_immediately(self) -> None:
        tracker = IouTracker(min_hits=1)
        tracker.update([detection(10, 10)], timestamp=0.0)
        assert tracker.tracks[0].state is TrackState.CONFIRMED

    def test_track_is_dropped_after_max_age(self) -> None:
        tracker = IouTracker(min_hits=1, max_age=3)
        tracker.update([detection(100, 100)], timestamp=0.0)
        assert len(tracker.tracks) == 1

        for step in range(3):
            tracker.update([], timestamp=0.1 * (step + 1))
        assert len(tracker.tracks) == 1, "still within max_age"

        tracker.update([], timestamp=0.5)
        assert tracker.tracks == ()

    def test_reset_clears_state(self) -> None:
        tracker = IouTracker(min_hits=1)
        tracker.update([detection(1, 1)], timestamp=0.0)
        tracker.reset()
        assert tracker.tracks == ()


class TestAnalytics:
    def test_dwell_measures_observed_span(self) -> None:
        tracker = IouTracker(min_hits=1)
        tracker.update([detection(100, 100)], timestamp=10.0)
        tracker.update([detection(103, 100)], timestamp=14.5)

        assert tracker.tracks[0].dwell_seconds == pytest.approx(4.5)

    def test_displacement_tracks_movement(self) -> None:
        tracker = IouTracker(min_hits=1, iou_threshold=0.05)
        tracker.update([detection(100, 100)], timestamp=0.0)
        tracker.update([detection(140, 100)], timestamp=0.5)

        assert tracker.tracks[0].displacement == pytest.approx(40.0, abs=1.0)

    def test_stationary_object_has_no_displacement(self) -> None:
        tracker = IouTracker(min_hits=1)
        tracker.update([detection(100, 100)], timestamp=0.0)
        tracker.update([detection(100, 100)], timestamp=1.0)
        assert tracker.tracks[0].displacement == pytest.approx(0.0)

    def test_centroid_history_is_bounded(self) -> None:
        """A long-lived track must not accumulate history without limit."""
        tracker = IouTracker(min_hits=1, max_centroid_history=10)
        for step in range(50):
            tracker.update([detection(100, 100)], timestamp=step * 0.1)
        assert len(tracker.tracks[0].centroids) <= 10

    def test_track_payload_is_serialisable(self) -> None:
        tracker = IouTracker(min_hits=1)
        tracker.update([detection(100, 100)], timestamp=0.0)
        payload = tracker.tracks[0].to_dict()
        assert set(payload) == {
            "track_id",
            "class_name",
            "state",
            "hits",
            "dwell_seconds",
            "displacement_px",
            "confidence",
        }

    def test_count_by_class(self) -> None:
        detections = [
            detection(0, 0),
            detection(100, 0),
            detection(200, 0, class_id=2, class_name="car"),
        ]
        assert count_by_class(detections) == {"person": 2, "car": 1}
