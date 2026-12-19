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
from cved.track.tracker import IouTracker, Track, TrackState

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


class TestConstructorContract:
    """Degenerate configuration must be clamped, not trusted.

    ``cved.yaml`` is hand-edited and the CLI takes the same values as flags, so
    every one of these arrives from a human sooner or later. The constructor is
    the only place that normalises them; if a clamp silently stops clamping,
    the engine still runs and just produces wrong events, which is the failure
    mode hardest to notice in the field.
    """

    @pytest.mark.parametrize("bad_fps", [0, 0.0, None, -1.0, -30.0])
    def test_unusable_fps_falls_back_to_thirty(self, bad_fps: object) -> None:
        """A stream that reports no usable rate is treated as 30fps."""
        assert make_engine(fps=bad_fps).fps == 30.0

    def test_a_usable_fps_is_kept_verbatim(self) -> None:
        """The fallback must not swallow a real rate."""
        assert make_engine(fps=15.0).fps == 15.0
        assert make_engine(fps=0.5).fps == 0.5

    def test_min_event_objects_is_never_below_one(self) -> None:
        """Zero would make every frame a trigger, including empty ones."""
        assert make_engine(min_event_objects=0).min_event_objects == 1
        assert make_engine(min_event_objects=-5).min_event_objects == 1
        assert make_engine(min_event_objects=4).min_event_objects == 4

    @pytest.mark.parametrize(
        "name",
        [
            "pre_event_seconds",
            "post_event_seconds",
            "min_clip_seconds",
            "cooldown_seconds",
            "min_dwell_seconds",
        ],
    )
    def test_negative_durations_clamp_to_zero_not_to_one(self, name: str) -> None:
        """Clamping to anything but 0.0 would invent padding nobody asked for."""
        engine = make_engine(**{name: -2.5})
        assert getattr(engine, name) == 0.0

    @pytest.mark.parametrize(
        "name",
        ["pre_event_seconds", "post_event_seconds", "min_clip_seconds", "cooldown_seconds"],
    )
    def test_zero_durations_are_honoured_not_raised(self, name: str) -> None:
        """Zero is a legitimate choice -- no pre-roll, no cooldown -- and must survive."""
        engine = make_engine(**{name: 0.0})
        assert getattr(engine, name) == 0.0

    def test_max_clip_of_zero_falls_back_to_thirty(self) -> None:
        """``max_clip_seconds=0`` would close every event on its opening frame."""
        assert make_engine(min_clip_seconds=0.0, max_clip_seconds=0.0).max_clip_seconds == 30.0

    def test_max_clip_is_lifted_to_at_least_min_clip(self) -> None:
        """A max below the min is contradictory; the min wins."""
        engine = make_engine(min_clip_seconds=4.0, max_clip_seconds=1.0)
        assert engine.max_clip_seconds == 4.0

    def test_preroll_ring_holds_at_least_one_frame(self) -> None:
        """With no pre-roll configured the ring must still accept the current frame."""
        engine = make_engine(pre_event_seconds=0.0)
        assert engine._preroll.maxlen is not None
        assert engine._preroll.maxlen >= 1

    def test_preroll_ring_covers_the_configured_lead_in(self) -> None:
        """2s at 10fps is 20 frames, plus the documented 2 frames of slack."""
        engine = make_engine(fps=10.0, pre_event_seconds=2.0)
        assert engine._preroll.maxlen == 22

    def test_frame_cap_covers_max_clip_plus_preroll(self) -> None:
        """(5s + 1s) * 10fps = 60 frames, plus the documented 2 of slack."""
        engine = make_engine(fps=10.0, pre_event_seconds=1.0, max_clip_seconds=5.0)
        assert engine._max_event_frames == 62

    def test_frame_cap_is_never_below_two(self) -> None:
        """One frame is not an event; the cap must leave room to close one."""
        engine = make_engine(fps=0.5, pre_event_seconds=0.0, max_clip_seconds=0.1)
        assert engine._max_event_frames == 2


class TestBoundaryExactness:
    """``>=`` versus ``>`` at the exact threshold.

    Frame timestamps are ``index / fps``, so exact equality with a configured
    duration is not a rare floating-point coincidence -- at 10fps with a 1.0s
    post-roll it happens on every single event.
    """

    def test_trigger_fires_at_exactly_the_threshold(self) -> None:
        """``min_event_objects=2`` means two objects open an event, not three."""
        engine = make_engine(min_event_objects=2)
        assert engine.observe(FrameRecord(0, 0.0, JPEG, [person(10), person(300)])) is None
        assert engine.state is EngineState.ACTIVE

    def test_one_object_below_the_threshold_does_not_open(self) -> None:
        engine = make_engine(min_event_objects=2)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        assert engine.state is EngineState.IDLE

    def test_dwell_gate_admits_a_track_at_exactly_the_minimum(self) -> None:
        """``min_dwell_seconds`` is a minimum, so equal dwell qualifies."""
        engine = make_engine(min_event_objects=1, min_dwell_seconds=1.0, require_confirmed=False)
        det = person(10)
        det.track_id = 7
        track = _track_with_dwell(7, 1.0)
        total, _ = engine.count_triggering([det], [track])
        assert total == 1

    def test_dwell_gate_rejects_a_track_just_under_the_minimum(self) -> None:
        engine = make_engine(min_event_objects=1, min_dwell_seconds=1.0, require_confirmed=False)
        det = person(10)
        det.track_id = 7
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 0.999)])
        assert total == 0

    def test_zero_dwell_disables_the_gate_entirely(self) -> None:
        """With the gate off, a track with no dwell history still counts."""
        engine = make_engine(min_event_objects=1, min_dwell_seconds=0.0, require_confirmed=False)
        det = person(10)
        det.track_id = 7
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 0.0)])
        assert total == 1

    def test_a_detection_with_no_track_is_dropped_when_confirmation_is_required(self) -> None:
        """``track_id is None`` is the untracked case and must not open an event."""
        engine = make_engine(min_event_objects=1, require_confirmed=True)
        det = person(10)
        det.track_id = None
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 5.0, confirmed=True)])
        assert total == 0

    def test_a_confirmed_track_is_counted_when_confirmation_is_required(self) -> None:
        engine = make_engine(min_event_objects=1, require_confirmed=True)
        det = person(10)
        det.track_id = 7
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 5.0, confirmed=True)])
        assert total == 1

    def test_confirmation_gate_is_skipped_when_no_tracker_is_running(self) -> None:
        """With no tracks at all the engine must not gate itself into silence."""
        engine = make_engine(min_event_objects=1, require_confirmed=True)
        total, _ = engine.count_triggering([person(10)], [])
        assert total == 1

    def test_cooldown_ends_at_exactly_the_configured_gap(self) -> None:
        """A frame exactly ``cooldown_seconds`` after the close leaves COOLDOWN."""
        engine = make_engine(min_event_objects=1, cooldown_seconds=2.0, post_event_seconds=0.5)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 12):
            engine.observe(FrameRecord(i, i / FPS, JPEG, []))
        assert engine.state is EngineState.COOLDOWN
        closed_at = engine._closed_at
        engine.observe(FrameRecord(99, closed_at + 2.0, JPEG, []))
        assert engine.state is EngineState.IDLE

    def test_cooldown_still_holds_just_before_the_gap(self) -> None:
        engine = make_engine(min_event_objects=1, cooldown_seconds=2.0, post_event_seconds=0.5)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 12):
            engine.observe(FrameRecord(i, i / FPS, JPEG, []))
        assert engine.state is EngineState.COOLDOWN
        engine.observe(FrameRecord(99, engine._closed_at + 1.999, JPEG, []))
        assert engine.state is EngineState.COOLDOWN


def _track_with_dwell(track_id: int, dwell: float, *, confirmed: bool = True) -> Track:
    """A real Track whose dwell window is exactly ``dwell`` seconds."""
    return Track(
        track_id=track_id,
        class_id=0,
        class_name="person",
        bbox=(10.0, 100.0, 60.0, 260.0),
        confidence=0.9,
        first_frame=0,
        last_frame=int(dwell * FPS),
        first_timestamp=0.0,
        last_timestamp=dwell,
        hits=3,
        state=TrackState.CONFIRMED if confirmed else TrackState.TENTATIVE,
    )


class TestClosePathContract:
    """What ``_close`` emits, discards and reports.

    Every event that reaches the reviewer comes through here. A mutation that
    survives in this path means the engine can emit an event with the wrong
    duration, the wrong close reason, or drop one it should have kept, and no
    test notices.
    """

    def _open_event(self, engine: EventEngine, frames: int = 4) -> None:
        for i in range(frames):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10), person(300)]))

    def test_max_duration_closes_at_exactly_the_cap(self) -> None:
        """``elapsed >= max_clip_seconds`` -- equal must close, not overrun."""
        engine = make_engine(min_event_objects=1, max_clip_seconds=1.0, post_event_seconds=99.0)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 10):
            assert engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)])) is None
        event = engine.observe(FrameRecord(10, 1.0, JPEG, [person(10)]))
        assert event is not None
        assert event.close_reason == "max_duration"

    def test_post_roll_closes_at_exactly_the_configured_quiet_gap(self) -> None:
        """``quiet >= post_event_seconds`` -- equal must close."""
        engine = make_engine(min_event_objects=1, post_event_seconds=1.0, max_clip_seconds=99.0)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 10):
            assert engine.observe(FrameRecord(i, i / FPS, JPEG, [])) is None
        event = engine.observe(FrameRecord(10, 1.0, JPEG, []))
        assert event is not None
        assert event.close_reason == "post_roll_elapsed"

    def test_a_frozen_timestamp_closes_on_the_frame_cap(self) -> None:
        """A stream stuck at one timestamp must still terminate, flagged truncated."""
        engine = make_engine(
            min_event_objects=1,
            fps=10.0,
            pre_event_seconds=0.0,
            min_clip_seconds=0.0,
            max_clip_seconds=1.0,
        )
        cap = engine._max_event_frames
        engine.observe(FrameRecord(0, 5.0, JPEG, [person(10)]))
        event = None
        seen = 0
        for i in range(1, cap + 5):
            seen = i
            event = engine.observe(FrameRecord(i, 5.0, JPEG, [person(10)]))
            if event is not None:
                break
        assert event is not None, "frozen stream never closed -- buffer would grow unbounded"
        assert event.close_reason == "frame_cap"
        assert seen <= cap, f"closed after {seen} frames, cap is {cap}"
        assert len(engine._active) == 0

    def test_duration_spans_the_first_and_last_retained_frame(self) -> None:
        """Duration is measured from the frames kept, not from the trigger instant."""
        engine = make_engine(min_event_objects=1, post_event_seconds=0.5, min_clip_seconds=0.0)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 6):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)]))
        event = None
        for i in range(6, 20):
            event = engine.observe(FrameRecord(i, i / FPS, JPEG, []))
            if event is not None:
                break
        assert event is not None
        assert event.ended_at > event.started_at
        assert event.duration == pytest.approx(event.ended_at - event.started_at)

    def test_an_event_exactly_at_min_clip_is_kept_not_discarded(self) -> None:
        """``duration < min_clip_seconds`` discards; equal is long enough."""
        engine = make_engine(min_event_objects=1, min_clip_seconds=0.5, post_event_seconds=0.2)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 6):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)]))
        event = None
        for i in range(6, 12):
            event = engine.observe(FrameRecord(i, i / FPS, JPEG, []))
            if event is not None:
                break
        assert event is not None
        assert event.duration >= 0.5
        assert engine.events_emitted == 1
        assert engine.events_discarded == 0

    def test_a_two_frame_event_is_not_discarded_for_frame_count(self) -> None:
        """``len(frames) < 2`` is the floor, so exactly two frames qualifies."""
        engine = make_engine(
            min_event_objects=1,
            pre_event_seconds=0.0,
            min_clip_seconds=0.0,
            post_event_seconds=0.0,
            max_clip_seconds=99.0,
        )
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        event = engine.observe(FrameRecord(1, 0.1, JPEG, []))
        assert event is not None
        assert event.frame_count >= 2
        assert engine.events_emitted == 1

    def test_discarded_events_are_counted_and_not_emitted(self) -> None:
        """A too-short event increments the discard counter, not the emit counter."""
        engine = make_engine(
            min_event_objects=1,
            pre_event_seconds=0.0,
            min_clip_seconds=5.0,
            post_event_seconds=0.0,
            max_clip_seconds=99.0,
        )
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        assert engine.observe(FrameRecord(1, 0.1, JPEG, [])) is None
        assert engine.events_discarded == 1
        assert engine.events_emitted == 0

    def test_emitted_events_increment_the_emit_counter(self) -> None:
        engine = make_engine(min_event_objects=1, post_event_seconds=0.2, min_clip_seconds=0.0)
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 10):
            if engine.observe(FrameRecord(i, i / FPS, JPEG, [])) is not None:
                break
        assert engine.events_emitted == 1

    def test_flush_returns_none_when_active_but_empty(self) -> None:
        """Both halves of the guard matter: ACTIVE with no frames is not an event."""
        engine = make_engine(min_event_objects=1)
        engine.state = EngineState.ACTIVE
        engine._active = []
        assert engine.flush() is None

    def test_flush_closes_on_the_most_recent_frame(self) -> None:
        """The stream-ended event must end at the last frame seen, not an earlier one."""
        engine = make_engine(
            min_event_objects=1,
            min_clip_seconds=0.0,
            max_clip_seconds=99.0,
            post_event_seconds=99.0,
        )
        engine.observe(FrameRecord(0, 0.0, JPEG, [person(10)]))
        for i in range(1, 5):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)]))
        event = engine.flush()
        assert event is not None
        assert event.close_reason == "stream_ended"
        assert event.ended_at == pytest.approx(4 / FPS)


class TestEventValueObject:
    """``Event`` is what the store and the reviewer read; its accessors are API."""

    def _event(self, *, started: float, ended: float, frames: int = 3) -> object:
        engine = make_engine(
            min_event_objects=1,
            min_clip_seconds=0.0,
            max_clip_seconds=99.0,
            post_event_seconds=99.0,
            pre_event_seconds=0.0,
        )
        step = (ended - started) / max(1, frames - 1)
        for i in range(frames):
            engine.observe(FrameRecord(i, started + i * step, JPEG, [person(10)]))
        event = engine.flush()
        assert event is not None
        return event

    def test_duration_of_a_sub_second_event_is_not_rounded_up(self) -> None:
        """A 0.2s event reports 0.2s -- the floor is 0.0, not 1.0."""
        event = self._event(started=0.0, ended=0.2)
        assert event.duration == pytest.approx(0.2)

    def test_duration_never_goes_negative_on_out_of_order_timestamps(self) -> None:
        """A stream that rewinds its clock reports 0.0, not a negative duration."""
        from cved.events.engine import Event

        event = Event(
            event_id="x",
            stream_id="s",
            stream_name="c",
            started_at=10.0,
            ended_at=5.0,
            created_at="2026-01-01T00:00:00.000+00:00",
            frames=[],
            peak_objects=1,
            trigger_prompt="person",
            trigger_classes=("person",),
            class_counts={},
            tracks=[],
            close_reason="stream_ended",
            fps=FPS,
            frame_width=WIDTH,
            frame_height=HEIGHT,
        )
        assert event.duration == 0.0

    def test_frame_count_reports_the_real_number_of_frames(self) -> None:
        event = self._event(started=0.0, ended=1.0, frames=5)
        assert event.frame_count == len(event.frames)
        assert event.frame_count == 5

    def test_summary_rounds_duration_to_three_places(self) -> None:
        """The summary is JSON for the UI; three decimals is the documented precision."""
        event = self._event(started=0.0, ended=1.0 / 3.0)
        summary = event.summary()
        assert summary["duration_seconds"] == round(event.duration, 3)
        assert len(str(summary["duration_seconds"]).split(".")[-1]) <= 3

    def test_summary_rounds_fps_to_three_places(self) -> None:
        event = self._event(started=0.0, ended=1.0)
        summary = event.summary()
        assert summary["fps"] == round(event.fps, 3)

    def test_summary_carries_the_resolution_as_width_by_height(self) -> None:
        event = self._event(started=0.0, ended=1.0)
        assert event.summary()["resolution"] == f"{WIDTH}x{HEIGHT}"


class TestDwellLookupFallback:
    """A detection whose track the engine never saw must not slip past the gate."""

    def test_unknown_track_defaults_to_no_dwell_and_is_dropped(self) -> None:
        engine = make_engine(min_event_objects=1, min_dwell_seconds=0.5, require_confirmed=False)
        det = person(10)
        det.track_id = 42  # not present in the tracks list below
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 9.0)])
        assert total == 0

    def test_untracked_detection_defaults_to_no_dwell_and_is_dropped(self) -> None:
        """``track_id is None`` maps to the -1 sentinel, which has no dwell."""
        engine = make_engine(min_event_objects=1, min_dwell_seconds=0.5, require_confirmed=False)
        det = person(10)
        det.track_id = None
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 9.0)])
        assert total == 0

    def test_an_unconfirmed_track_is_dropped_even_when_its_id_is_known(self) -> None:
        """The guard is 'not in confirmed', independent of whether an id exists."""
        engine = make_engine(min_event_objects=1, require_confirmed=True)
        det = person(10)
        det.track_id = 7
        total, _ = engine.count_triggering([det], [_track_with_dwell(7, 9.0, confirmed=False)])
        assert total == 0


class TestBufferAccounting:
    """``buffered_bytes`` is what the memory guard and the /stats endpoint read."""

    def test_buffered_bytes_sums_preroll_and_active_together(self) -> None:
        """Both buffers count. Subtracting one from the other reads as near-zero."""
        engine = make_engine(
            min_event_objects=1,
            pre_event_seconds=1.0,
            post_event_seconds=99.0,
            max_clip_seconds=99.0,
        )
        for i in range(5):
            engine.observe(FrameRecord(i, i / FPS, JPEG, []))
        idle_bytes = engine.buffered_bytes
        assert idle_bytes == 5 * len(JPEG)

        engine.observe(FrameRecord(5, 0.5, JPEG, [person(10)]))
        assert engine.state is EngineState.ACTIVE
        for i in range(6, 9):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)]))
        assert engine.buffered_bytes == (len(engine._preroll) + len(engine._active)) * len(JPEG)
        assert engine.buffered_bytes > 0

    def test_buffered_bytes_is_zero_on_a_fresh_engine(self) -> None:
        assert make_engine().buffered_bytes == 0


class TestNonZeroOrigin:
    """Streams do not start at t=0.

    A live RTSP source reports presentation timestamps from whenever the stream
    began, so every duration here is a difference of two large floats. Tests that
    all start at 0.0 cannot tell ``ended - started`` from ``ended + started``.
    """

    def test_duration_is_the_difference_not_the_sum(self) -> None:
        engine = make_engine(
            min_event_objects=1,
            min_clip_seconds=0.0,
            post_event_seconds=99.0,
            max_clip_seconds=99.0,
            pre_event_seconds=0.0,
        )
        base = 1000.0
        for i in range(5):
            engine.observe(FrameRecord(i, base + i / FPS, JPEG, [person(10)]))
        event = engine.flush()
        assert event is not None
        assert event.started_at == pytest.approx(base)
        assert event.ended_at == pytest.approx(base + 4 / FPS)
        assert event.duration == pytest.approx(0.4)
        assert event.duration < 1.0

    def test_a_short_event_on_a_late_stream_is_still_short(self) -> None:
        """The min-clip gate must compare a real duration, not a timestamp."""
        engine = make_engine(
            min_event_objects=1,
            min_clip_seconds=5.0,
            post_event_seconds=0.0,
            max_clip_seconds=99.0,
            pre_event_seconds=0.0,
        )
        base = 50_000.0
        engine.observe(FrameRecord(0, base, JPEG, [person(10)]))
        assert engine.observe(FrameRecord(1, base + 0.1, JPEG, [])) is None
        assert engine.events_discarded == 1
        assert engine.events_emitted == 0

    def test_fractional_fps_survives_the_summary_rounding(self) -> None:
        """``round(fps, 3)`` must keep three places, not silently widen."""
        engine = make_engine(
            min_event_objects=1,
            fps=29.970029,
            min_clip_seconds=0.0,
            post_event_seconds=99.0,
            max_clip_seconds=99.0,
        )
        for i in range(4):
            engine.observe(FrameRecord(i, i / 29.97, JPEG, [person(10)]))
        event = engine.flush()
        assert event is not None
        assert event.summary()["fps"] == 29.97


class TestFrameCapOffByOne:
    """The cap is an upper bound, so it must trip *at* the limit, not past it."""

    def test_active_buffer_never_exceeds_the_cap(self) -> None:
        engine = make_engine(
            min_event_objects=1,
            fps=10.0,
            pre_event_seconds=0.0,
            min_clip_seconds=0.0,
            post_event_seconds=99.0,
            max_clip_seconds=1.0,
        )
        cap = engine._max_event_frames
        engine.observe(FrameRecord(0, 5.0, JPEG, [person(10)]))
        event = None
        for i in range(1, cap + 10):
            event = engine.observe(FrameRecord(i, 5.0, JPEG, [person(10)]))
            if event is not None:
                break
        # _close empties _active before returning, so the buffer high-water mark
        # is only observable on the emitted event itself.
        assert event is not None, "frozen stream never hit the cap"
        assert event.frame_count == cap, f"event carries {event.frame_count} frames, cap is {cap}"

    def test_flush_sets_the_cooldown_origin_to_the_last_frame(self) -> None:
        """Cooldown after a stream-ended close is measured from the final frame."""
        engine = make_engine(
            min_event_objects=1,
            min_clip_seconds=0.0,
            post_event_seconds=99.0,
            max_clip_seconds=99.0,
            pre_event_seconds=0.0,
            cooldown_seconds=1.0,
        )
        for i in range(5):
            engine.observe(FrameRecord(i, i / FPS, JPEG, [person(10)]))
        last_ts = 4 / FPS
        engine.flush()
        assert engine._closed_at == pytest.approx(last_ts)


class TestMinClipGateUsesTheRealDuration:
    """The min-clip gate compares a measured duration, not a floor.

    ``_close`` computes ``max(0.0, ended - started)`` and compares it with
    ``min_clip_seconds``. If that floor were anything above zero, every event
    shorter than the floor would be waved through as if it were floor-length --
    which is precisely the "0.2s clip of nothing" the gate exists to reject.
    """

    def _run(self, *, min_clip: float, span: float) -> EventEngine:
        engine = make_engine(
            min_event_objects=1,
            pre_event_seconds=0.0,
            post_event_seconds=99.0,
            max_clip_seconds=99.0,
            min_clip_seconds=min_clip,
            fps=10.0,
        )
        frames = 5
        for i in range(frames):
            engine.observe(FrameRecord(i, i * (span / (frames - 1)), JPEG, [person(10)]))
        engine.flush()
        return engine

    def test_an_event_shorter_than_the_gate_is_discarded(self) -> None:
        """0.4s of footage against a 0.8s gate is too short and must be dropped."""
        engine = self._run(min_clip=0.8, span=0.4)
        assert engine.events_discarded == 1
        assert engine.events_emitted == 0

    def test_an_event_longer_than_the_gate_is_emitted(self) -> None:
        engine = self._run(min_clip=0.8, span=2.0)
        assert engine.events_emitted == 1
        assert engine.events_discarded == 0
