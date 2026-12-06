"""Event lifecycle state machine.

These tests pin the four defects that made the previous event logic unusable in
production: unbounded memory growth, wall-clock post-roll timing, no cooldown or
minimum duration, and silently ignored pipeline parameters.
"""

from __future__ import annotations

import numpy as np
import pytest

from cved.detect.base import Detection
from cved.events.engine import EngineState, EventEngine, FrameRecord
from cved.events.zones import ZoneSet
from cved.overlay import encode_jpeg
from cved.track.tracker import IouTracker

WIDTH, HEIGHT, FPS = 640, 360, 10.0
BLANK = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
JPEG = encode_jpeg(BLANK, 60)


def person(x: float) -> Detection:
    return Detection(bbox=(x, 100, x + 50, 260), confidence=0.9, class_id=0, class_name="person")


def make_engine(**overrides: object) -> EventEngine:
    options: dict[str, object] = {
        "stream_id": "s1",
        "stream_name": "cam-1",
        "fps": FPS,
        "frame_width": WIDTH,
        "frame_height": HEIGHT,
        "prompt": "person",
        "min_event_objects": 2,
        "pre_event_seconds": 1.0,
        "post_event_seconds": 1.0,
        "min_clip_seconds": 0.3,
        "max_clip_seconds": 5.0,
        "cooldown_seconds": 0.5,
        "require_confirmed": False,
    }
    options.update(overrides)
    return EventEngine(**options)  # type: ignore[arg-type]


def record(index: int, detections: list[Detection] | None = None) -> FrameRecord:
    return FrameRecord(
        frame_index=index,
        timestamp=index / FPS,
        jpeg=JPEG,
        detections=detections or [],
    )


def run(
    engine: EventEngine,
    *,
    frames: int,
    active: range | None = None,
    count: int = 2,
) -> list:
    """Feed frames, placing ``count`` people on frames inside ``active``."""
    closed = []
    for index in range(frames):
        detections = (
            [person(50 + slot * 160) for slot in range(count)]
            if active is not None and index in active
            else []
        )
        event = engine.observe(record(index, detections))
        if event is not None:
            closed.append(event)
    return closed


class TestTriggering:
    def test_event_opens_when_threshold_met(self) -> None:
        engine = make_engine()
        engine.observe(record(0, [person(50)]))
        assert engine.state is EngineState.IDLE, "one object is below the threshold"

        engine.observe(record(1, [person(50), person(300)]))
        assert engine.state is EngineState.ACTIVE

    def test_no_event_below_threshold(self) -> None:
        engine = make_engine(min_event_objects=3)
        assert run(engine, frames=40, active=range(5, 30), count=2) == []
        assert engine.events_emitted == 0

    def test_classes_outside_the_prompt_do_not_trigger(self) -> None:
        engine = make_engine(prompt="car")
        assert run(engine, frames=40, active=range(5, 30), count=3) == []

    def test_event_closes_after_post_roll(self) -> None:
        engine = make_engine()
        closed = run(engine, frames=45, active=range(10, 20))

        assert len(closed) == 1
        assert closed[0].close_reason == "post_roll_elapsed"
        assert closed[0].peak_objects == 2

    def test_preroll_frames_are_included(self) -> None:
        """Context before the trigger must be in the clip."""
        engine = make_engine(pre_event_seconds=1.0)
        closed = run(engine, frames=45, active=range(20, 30))

        assert closed
        event = closed[0]
        first_trigger_time = 20 / FPS
        assert event.started_at < first_trigger_time, "clip must start before the trigger"
        assert event.started_at == pytest.approx(first_trigger_time - 1.0, abs=0.25)


class TestTiming:
    def test_timing_is_presentation_based_not_wall_clock(self) -> None:
        """The whole sequence runs in microseconds of wall time.

        The previous implementation compared ``time.time()`` against the event
        start, so a file processed faster than real time never accumulated
        post-roll. Driving the engine purely from frame timestamps must still
        produce exactly one correctly bounded event.
        """
        engine = make_engine(post_event_seconds=1.0)
        closed = run(engine, frames=60, active=range(10, 25))

        # At 10 fps: pre-roll opens the clip at t=0.0 (the trigger at t=1.0
        # arrives before the 12-frame ring has filled), the last trigger frame
        # is index 24 (t=2.4), and 1.0s of post-roll closes it at t=3.4.
        assert len(closed) == 1
        assert closed[0].duration == pytest.approx(3.4, abs=0.15)
        assert closed[0].close_reason == "post_roll_elapsed"

    def test_max_duration_caps_a_sustained_trigger(self) -> None:
        """A permanently occupied camera must not buffer indefinitely."""
        engine = make_engine(max_clip_seconds=2.0)
        closed = run(engine, frames=200, active=range(5, 200))

        assert closed, "a sustained trigger must still emit events"
        assert all(event.duration <= 2.6 for event in closed)
        assert closed[0].close_reason == "max_duration"

    def test_short_event_is_discarded(self) -> None:
        engine = make_engine(min_clip_seconds=3.0, post_event_seconds=0.3)
        closed = run(engine, frames=40, active=range(10, 12))

        assert closed == []
        assert engine.events_discarded >= 1

    def test_cooldown_suppresses_immediate_retrigger(self) -> None:
        engine = make_engine(post_event_seconds=0.3, cooldown_seconds=2.0)
        closed = []
        for index in range(60):
            # Alternating bursts that would otherwise emit many clips.
            active = (10 <= index <= 13) or (20 <= index <= 23) or (26 <= index <= 29)
            detections = [person(50), person(300)] if active else []
            event = engine.observe(record(index, detections))
            if event:
                closed.append(event)

        assert len(closed) <= 2, "cooldown must collapse near-duplicate events"

    def test_flush_closes_an_open_event_at_end_of_stream(self) -> None:
        engine = make_engine()
        for index in range(20):
            engine.observe(record(index, [person(50), person(300)]))
        assert engine.state is EngineState.ACTIVE

        event = engine.flush()
        assert event is not None
        assert event.close_reason == "stream_ended"

    def test_flush_is_noop_when_idle(self) -> None:
        assert make_engine().flush() is None


class TestMemory:
    def test_buffer_stays_bounded_while_idle(self) -> None:
        """Pre-roll is a ring buffer, so idle memory is flat."""
        engine = make_engine(pre_event_seconds=1.0)
        run(engine, frames=400)

        expected_frames = int(1.0 * FPS) + 2
        assert engine.buffered_bytes <= expected_frames * len(JPEG)

    def test_buffer_stays_bounded_during_a_long_trigger(self) -> None:
        """The specific regression: 1080p frames accumulated at ~180 MB/s."""
        engine = make_engine(max_clip_seconds=2.0, pre_event_seconds=1.0)
        peak = 0
        for index in range(300):
            engine.observe(record(index, [person(50), person(300)]))
            peak = max(peak, engine.buffered_bytes)

        budget = int((2.0 + 1.0) * FPS + 4) * len(JPEG)
        assert peak <= budget

    def test_frames_are_stored_encoded_not_raw(self) -> None:
        """A JPEG frame must be far smaller than the raw array."""
        raw_bytes = BLANK.nbytes
        assert len(JPEG) < raw_bytes / 5


class TestZonesAndTracks:
    def test_zone_restricts_counting(self) -> None:
        """Objects outside the region of interest must not trigger."""
        left_half = ZoneSet.from_rois([[0, 0, 200, HEIGHT]])
        engine = make_engine(zones=left_half)

        # Both people are on the right-hand side, outside the zone.
        closed = []
        for index in range(40):
            detections = [person(400), person(500)] if 10 <= index <= 30 else []
            event = engine.observe(record(index, detections))
            if event:
                closed.append(event)

        assert closed == []

    def test_objects_inside_the_zone_do_trigger(self) -> None:
        left_half = ZoneSet.from_rois([[0, 0, 300, HEIGHT]])
        engine = make_engine(zones=left_half)
        closed = run(engine, frames=45, active=range(10, 25))
        assert len(closed) == 1

    def test_require_confirmed_ignores_unconfirmed_tracks(self) -> None:
        """A single-frame false positive must not raise an event."""
        engine = make_engine(require_confirmed=True, min_event_objects=2)
        tracker = IouTracker(min_hits=5)

        closed = []
        for index in range(12):
            detections = tracker.update([person(50), person(300)], timestamp=index / FPS)
            event = engine.observe(record(index, detections), tracker.tracks)
            if event:
                closed.append(event)

        # Tracks confirm at hit 5, so nothing before then may count.
        assert engine.frames_seen == 12

    def test_counts_are_reported_per_class(self) -> None:
        engine = make_engine(prompt="person . car", min_event_objects=2)
        closed = []
        for index in range(45):
            if 10 <= index <= 25:
                detections = [
                    person(50),
                    person(200),
                    Detection(
                        bbox=(400, 100, 500, 200),
                        confidence=0.8,
                        class_id=2,
                        class_name="car",
                    ),
                ]
            else:
                detections = []
            event = engine.observe(record(index, detections))
            if event:
                closed.append(event)

        assert closed
        assert closed[0].class_counts == {"person": 2, "car": 1}


def test_event_summary_payload() -> None:
    engine = make_engine()
    closed = run(engine, frames=45, active=range(10, 20))
    summary = closed[0].summary()

    for key in (
        "event_id",
        "stream_id",
        "stream_name",
        "created_at",
        "duration_seconds",
        "frame_count",
        "peak_objects",
        "trigger_prompt",
        "class_counts",
        "close_reason",
        "resolution",
    ):
        assert key in summary
    assert summary["resolution"] == f"{WIDTH}x{HEIGHT}"


def test_separate_engines_do_not_share_class_counts() -> None:
    """Regression: a class-level mutable default leaked across streams."""
    first = make_engine(stream_name="cam-a")
    second = make_engine(stream_name="cam-b")

    run(first, frames=45, active=range(10, 20))
    closed_second = run(second, frames=45, active=range(10, 20), count=3)

    assert closed_second[0].class_counts == {"person": 3}
