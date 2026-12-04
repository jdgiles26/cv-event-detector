"""Event store behaviour against a real SQLite database."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from cved.events.engine import Event, FrameRecord
from cved.store.sqlite_store import EventStore, ReviewStatus


def make_event(
    *,
    event_id: str,
    created_at: str,
    stream_id: str = "stream-1",
    stream_name: str = "cam-1",
    peak: int = 2,
    counts: dict[str, int] | None = None,
) -> Event:
    frames = [FrameRecord(frame_index=i, timestamp=i / 10, jpeg=b"x") for i in range(5)]
    return Event(
        event_id=event_id,
        stream_id=stream_id,
        stream_name=stream_name,
        started_at=0.0,
        ended_at=2.0,
        created_at=created_at,
        frames=frames,
        peak_objects=peak,
        trigger_prompt="person",
        trigger_classes=("person",),
        class_counts=counts if counts is not None else {"person": peak},
        tracks=[{"track_id": 1, "class_name": "person"}],
        close_reason="post_roll_elapsed",
        fps=10.0,
        frame_width=640,
        frame_height=360,
    )


@pytest.fixture
def store(tmp_path: Path) -> EventStore:
    with EventStore(tmp_path / "events.db") as instance:
        yield instance


class TestPersistence:
    def test_insert_and_read_back(self, store: EventStore, tmp_path: Path) -> None:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"video")

        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00"),
            clip_path=clip,
            metadata_path=tmp_path / "clip.json",
            keyframe_paths=[tmp_path / "kf0.jpg", tmp_path / "kf1.jpg"],
            codec="h264",
            size_bytes=5,
            browser_playable=True,
            review_status=ReviewStatus.PENDING,
        )

        record = store.get("e1")
        assert record is not None
        assert record.stream_name == "cam-1"
        assert record.class_counts == {"person": 2}
        assert record.tracks[0]["track_id"] == 1
        assert record.codec == "h264"
        assert record.browser_playable is True
        assert record.review_status == ReviewStatus.PENDING.value
        assert len(record.keyframe_paths) == 2

    def test_missing_event_returns_none(self, store: EventStore) -> None:
        assert store.get("nope") is None

    def test_data_survives_reopening(self, tmp_path: Path) -> None:
        path = tmp_path / "events.db"
        with EventStore(path) as first:
            first.insert_event(
                make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00")
            )
        with EventStore(path) as second:
            assert second.get("e1") is not None

    def test_reinsert_replaces(self, store: EventStore) -> None:
        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00", peak=2)
        )
        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00", peak=9)
        )
        records, total = store.query()
        assert total == 1
        assert records[0].peak_objects == 9

    def test_payload_exposes_api_urls(self, store: EventStore, tmp_path: Path) -> None:
        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00"),
            clip_path=tmp_path / "clip.mp4",
            keyframe_paths=[tmp_path / "kf0.jpg"],
        )
        payload = store.get("e1").to_payload()
        assert payload["clip_url"] == "/api/events/e1/clip"
        assert payload["keyframe_urls"] == ["/api/events/e1/keyframe/0"]
        assert payload["review"]["status"] == ReviewStatus.DISABLED.value


class TestQuerying:
    @pytest.fixture(autouse=True)
    def _seed(self, store: EventStore) -> None:
        store.insert_event(
            make_event(
                event_id="e1",
                created_at="2026-01-01T00:00:00.000+00:00",
                stream_id="s1",
                stream_name="cam-1",
                peak=2,
                counts={"person": 2},
            ),
            review_status=ReviewStatus.CONFIRMED,
        )
        store.insert_event(
            make_event(
                event_id="e2",
                created_at="2026-01-02T00:00:00.000+00:00",
                stream_id="s2",
                stream_name="cam-2",
                peak=5,
                counts={"car": 5},
            ),
            review_status=ReviewStatus.REJECTED,
        )
        store.insert_event(
            make_event(
                event_id="e3",
                created_at="2026-01-03T00:00:00.000+00:00",
                stream_id="s1",
                stream_name="cam-1",
                peak=7,
                counts={"person": 3, "car": 4},
            ),
            review_status=ReviewStatus.PENDING,
        )

    def test_newest_first_by_default(self, store: EventStore) -> None:
        records, total = store.query()
        assert total == 3
        assert [r.event_id for r in records] == ["e3", "e2", "e1"]

    def test_ascending_order(self, store: EventStore) -> None:
        records, _ = store.query(order="asc")
        assert [r.event_id for r in records] == ["e1", "e2", "e3"]

    def test_filter_by_stream(self, store: EventStore) -> None:
        records, total = store.query(stream_id="s1")
        assert total == 2
        assert {r.event_id for r in records} == {"e1", "e3"}

    def test_filter_by_review_status(self, store: EventStore) -> None:
        records, total = store.query(review_status=ReviewStatus.PENDING.value)
        assert total == 1
        assert records[0].event_id == "e3"

    def test_filter_by_class_present(self, store: EventStore) -> None:
        records, total = store.query(class_name="car")
        assert total == 2
        assert {r.event_id for r in records} == {"e2", "e3"}

    def test_filter_by_minimum_objects(self, store: EventStore) -> None:
        records, total = store.query(min_objects=5)
        assert total == 2
        assert all(r.peak_objects >= 5 for r in records)

    def test_filter_by_time_window(self, store: EventStore) -> None:
        records, total = store.query(
            since="2026-01-02T00:00:00.000+00:00",
            until="2026-01-02T23:59:59.999+00:00",
        )
        assert total == 1
        assert records[0].event_id == "e2"

    def test_combined_filters(self, store: EventStore) -> None:
        records, total = store.query(stream_id="s1", class_name="person")
        assert total == 2
        assert {r.event_id for r in records} == {"e1", "e3"}

    def test_pagination_reports_unpaged_total(self, store: EventStore) -> None:
        page, total = store.query(limit=2, offset=0)
        assert total == 3
        assert len(page) == 2

        page2, total2 = store.query(limit=2, offset=2)
        assert total2 == 3
        assert len(page2) == 1

    def test_limit_is_clamped(self, store: EventStore) -> None:
        records, _ = store.query(limit=10_000)
        assert len(records) <= 500

    def test_pending_reviews_helper(self, store: EventStore) -> None:
        assert [r.event_id for r in store.pending_reviews()] == ["e3"]


class TestReviewUpdates:
    def test_set_review_records_verdict(self, store: EventStore) -> None:
        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00"),
            review_status=ReviewStatus.PENDING,
        )
        updated = store.set_review(
            "e1",
            status=ReviewStatus.CONFIRMED,
            verdict={"event_confirmed": True, "severity": "high"},
            model="qwen2.5vl:3b",
            latency_ms=4200,
        )
        assert updated

        record = store.get("e1")
        assert record.review_status == ReviewStatus.CONFIRMED.value
        assert record.review_verdict["severity"] == "high"
        assert record.review_model == "qwen2.5vl:3b"
        assert record.review_latency_ms == 4200
        assert record.reviewed_at is not None

    def test_set_review_on_unknown_event_reports_false(self, store: EventStore) -> None:
        assert store.set_review("absent", status=ReviewStatus.ERROR) is False


class TestMaintenance:
    def test_delete(self, store: EventStore) -> None:
        store.insert_event(make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00"))
        assert store.delete("e1") is True
        assert store.delete("e1") is False
        assert store.get("e1") is None

    def test_prune_keeps_newest(self, store: EventStore) -> None:
        for index in range(10):
            store.insert_event(
                make_event(
                    event_id=f"e{index}",
                    created_at=f"2026-01-{index + 1:02d}T00:00:00.000+00:00",
                )
            )
        removed = store.prune(keep=3)
        assert removed == 7

        records, total = store.query()
        assert total == 3
        assert [r.event_id for r in records] == ["e9", "e8", "e7"]

    def test_statistics(self, store: EventStore) -> None:
        store.insert_event(
            make_event(event_id="e1", created_at="2026-01-01T00:00:00.000+00:00"),
            size_bytes=1000,
            review_status=ReviewStatus.CONFIRMED,
        )
        store.insert_event(
            make_event(
                event_id="e2",
                created_at="2026-01-02T00:00:00.000+00:00",
                stream_name="cam-2",
            ),
            size_bytes=2500,
            review_status=ReviewStatus.CONFIRMED,
        )

        stats = store.statistics()
        assert stats["events"] == 2
        assert stats["clip_bytes"] == 3500
        assert stats["by_review_status"]["confirmed"] == 2
        assert stats["by_stream"] == {"cam-1": 1, "cam-2": 1}
        assert stats["latest_event_at"] == "2026-01-02T00:00:00.000+00:00"
        assert stats["avg_duration_seconds"] == pytest.approx(2.0)

    def test_statistics_on_empty_store(self, store: EventStore) -> None:
        stats = store.statistics()
        assert stats["events"] == 0
        assert stats["latest_event_at"] is None


def test_concurrent_writes_from_threads(tmp_path: Path) -> None:
    """Workers write from their own threads while the API reads."""
    with EventStore(tmp_path / "events.db") as store:
        errors: list[Exception] = []

        def writer(offset: int) -> None:
            try:
                for index in range(20):
                    store.insert_event(
                        make_event(
                            event_id=f"t{offset}-{index}",
                            created_at=f"2026-02-01T00:00:{index:02d}.000+00:00",
                        )
                    )
                    store.query(limit=5)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        assert errors == []
        _, total = store.query(limit=1)
        assert total == 80
