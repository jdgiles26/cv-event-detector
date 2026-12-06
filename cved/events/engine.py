"""Event lifecycle state machine.

Replaces an implementation with four production-fatal defects:

1. **Unbounded memory.** Annotated 1080p frames were appended to a Python list
   for as long as the trigger held. At ~6 MB per frame and 30 fps that is
   ~180 MB per second of event, so a busy camera exhausted RAM. Frames are now
   held as JPEG bytes in a ring buffer sized from the real stream fps
   (~150 KB/frame at 1080p, a ~40x reduction) and the active event is hard
   capped by ``max_clip_seconds``.
2. **Wall-clock post-roll.** The close condition compared ``time.time()``
   against the event start, so processing a file faster than real time closed
   events after a few frames, while a stalled stream never closed one. All
   timing is now presentation-timestamp based, so behaviour is identical for a
   file, an RTSP feed and a test fixture.
3. **No cooldown and no minimum duration.** A trigger oscillating around the
   threshold emitted a flood of near-duplicate clips. There is now a cooldown
   window and a ``min_clip_seconds`` floor.
4. **Ignored pipeline parameters.** ``min_clip_duration``, ``max_clip_duration``
   and ``gdino_rois`` were accepted by the API and never read.
"""

from __future__ import annotations

import logging
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from ..detect.base import Detection
from ..detect.prompts import PromptResolution, resolve_prompt
from ..track.tracker import Track
from .zones import ZoneSet

logger = logging.getLogger(__name__)


class EngineState(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"
    COOLDOWN = "cooldown"


@dataclass(slots=True)
class FrameRecord:
    """One processed frame, retained as encoded JPEG to bound memory."""

    frame_index: int
    timestamp: float
    jpeg: bytes
    detections: list[Detection] = field(default_factory=list)
    triggering: int = 0

    @property
    def nbytes(self) -> int:
        return len(self.jpeg)


@dataclass(slots=True)
class Event:
    """A closed event, ready to be written to disk and reviewed."""

    event_id: str
    stream_id: str
    stream_name: str
    started_at: float
    ended_at: float
    created_at: str
    frames: list[FrameRecord]
    peak_objects: int
    trigger_prompt: str
    trigger_classes: tuple[str, ...]
    class_counts: dict[str, int]
    tracks: list[dict[str, object]]
    close_reason: str
    fps: float
    frame_width: int
    frame_height: int

    @property
    def duration(self) -> float:
        return max(0.0, self.ended_at - self.started_at)

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def summary(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "stream_id": self.stream_id,
            "stream_name": self.stream_name,
            "created_at": self.created_at,
            "duration_seconds": round(self.duration, 3),
            "frame_count": self.frame_count,
            "peak_objects": self.peak_objects,
            "trigger_prompt": self.trigger_prompt,
            "trigger_classes": list(self.trigger_classes),
            "class_counts": self.class_counts,
            "close_reason": self.close_reason,
            "fps": round(self.fps, 3),
            "resolution": f"{self.frame_width}x{self.frame_height}",
        }


class EventEngine:
    """Decides when a sequence of frames constitutes an event."""

    def __init__(
        self,
        *,
        stream_id: str,
        stream_name: str,
        fps: float,
        frame_width: int,
        frame_height: int,
        prompt: str | PromptResolution | None = None,
        zones: ZoneSet | None = None,
        min_event_objects: int = 3,
        pre_event_seconds: float = 5.0,
        post_event_seconds: float = 10.0,
        min_clip_seconds: float = 1.0,
        max_clip_seconds: float = 30.0,
        cooldown_seconds: float = 3.0,
        min_dwell_seconds: float = 0.0,
        require_confirmed: bool = True,
    ) -> None:
        self.stream_id = stream_id
        self.stream_name = stream_name
        self.fps = fps if fps and fps > 0 else 30.0
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.resolution = (frame_height, frame_width)

        self.prompt = prompt if isinstance(prompt, PromptResolution) else resolve_prompt(prompt)
        self.zones = zones or ZoneSet()
        self.min_event_objects = max(1, min_event_objects)
        self.pre_event_seconds = max(0.0, pre_event_seconds)
        self.post_event_seconds = max(0.0, post_event_seconds)
        self.min_clip_seconds = max(0.0, min_clip_seconds)
        self.max_clip_seconds = max(self.min_clip_seconds, max_clip_seconds) or 30.0
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.min_dwell_seconds = max(0.0, min_dwell_seconds)
        self.require_confirmed = require_confirmed

        # Pre-roll ring. +2 frames of slack so a trigger on the very next frame
        # still has the full configured lead-in available.
        self._preroll: deque[FrameRecord] = deque(
            maxlen=max(1, int(self.pre_event_seconds * self.fps) + 2)
        )
        self._max_event_frames = max(
            2, int((self.max_clip_seconds + self.pre_event_seconds) * self.fps) + 2
        )

        self.state = EngineState.IDLE
        self._active: list[FrameRecord] = []
        self._class_counts: dict[str, int] = {}
        self._event_started_at = 0.0
        self._last_trigger_at = 0.0
        self._peak_objects = 0
        self._closed_at = 0.0
        self._truncated = False

        self.events_emitted = 0
        self.events_discarded = 0
        self.frames_seen = 0

    # ------------------------------------------------------------------ public
    @property
    def buffered_bytes(self) -> int:
        return sum(record.nbytes for record in self._preroll) + sum(
            record.nbytes for record in self._active
        )

    def count_triggering(
        self,
        detections: Sequence[Detection],
        tracks: Sequence[Track] = (),
    ) -> tuple[int, dict[str, int]]:
        """Count detections that satisfy class, zone, confirmation and dwell."""
        dwell_by_track: dict[int, float] = {}
        confirmed: set[int] = set()
        for track in tracks:
            dwell_by_track[track.track_id] = track.dwell_seconds
            if track.state.value == "confirmed":
                confirmed.add(track.track_id)

        counts: dict[str, int] = {}
        total = 0
        for detection in detections:
            if not self.prompt.allows(detection.class_id):
                continue
            if not self.zones.contains(detection.centroid, self.resolution):
                continue
            # An unconfirmed track is a detection the tracker has seen once; it
            # must not open an event on its own.
            if (
                self.require_confirmed
                and tracks
                and (detection.track_id is None or detection.track_id not in confirmed)
            ):
                continue
            if self.min_dwell_seconds > 0.0:
                dwell = dwell_by_track.get(detection.track_id or -1, 0.0)
                if dwell < self.min_dwell_seconds:
                    continue
            total += 1
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        return total, counts

    def observe(
        self,
        record: FrameRecord,
        tracks: Sequence[Track] = (),
    ) -> Event | None:
        """Feed one frame to the state machine.

        Returns a closed :class:`Event` when this frame completes one, otherwise
        ``None``.
        """
        self.frames_seen += 1
        triggering, class_counts = self.count_triggering(record.detections, tracks)
        record.triggering = triggering
        is_trigger = triggering >= self.min_event_objects

        if self.state is EngineState.COOLDOWN:
            if record.timestamp - self._closed_at >= self.cooldown_seconds:
                self.state = EngineState.IDLE
            else:
                self._preroll.append(record)
                return None

        if self.state is EngineState.IDLE:
            self._preroll.append(record)
            if is_trigger:
                self._open(record, triggering, class_counts)
            return None

        # ACTIVE
        self._active.append(record)
        if is_trigger:
            self._last_trigger_at = record.timestamp
            self._peak_objects = max(self._peak_objects, triggering)
            for name, count in class_counts.items():
                self._class_counts[name] = max(self._class_counts.get(name, 0), count)

        elapsed = record.timestamp - self._event_started_at
        quiet = record.timestamp - self._last_trigger_at

        if elapsed >= self.max_clip_seconds:
            return self._close(record, tracks, "max_duration")
        if quiet >= self.post_event_seconds:
            return self._close(record, tracks, "post_roll_elapsed")
        if len(self._active) >= self._max_event_frames:
            # Defensive: a stream reporting a frozen timestamp must not grow
            # the buffer without bound.
            self._truncated = True
            return self._close(record, tracks, "frame_cap")
        return None

    def flush(self, tracks: Sequence[Track] = ()) -> Event | None:
        """Close any in-progress event, e.g. at end of stream."""
        if self.state is not EngineState.ACTIVE or not self._active:
            return None
        return self._close(self._active[-1], tracks, "stream_ended")

    # ----------------------------------------------------------------- private
    def _open(
        self,
        record: FrameRecord,
        triggering: int,
        class_counts: dict[str, int],
    ) -> None:
        self.state = EngineState.ACTIVE
        self._active = list(self._preroll)
        self._preroll.clear()
        self._event_started_at = self._active[0].timestamp if self._active else record.timestamp
        self._last_trigger_at = record.timestamp
        self._peak_objects = triggering
        self._class_counts = dict(class_counts)
        self._truncated = False
        logger.info(
            "Event opened on %s at t=%.2fs (%d objects, pre-roll %d frames)",
            self.stream_name,
            record.timestamp,
            triggering,
            len(self._active),
        )

    def _close(
        self,
        record: FrameRecord,
        tracks: Sequence[Track],
        reason: str,
    ) -> Event | None:
        frames = self._active
        self._active = []
        self.state = EngineState.COOLDOWN
        self._closed_at = record.timestamp

        started = frames[0].timestamp if frames else self._event_started_at
        ended = frames[-1].timestamp if frames else record.timestamp
        duration = max(0.0, ended - started)

        # Re-seed the pre-roll with the tail so a follow-on event keeps context.
        for tail in frames[-self._preroll.maxlen :] if frames else []:
            self._preroll.append(tail)

        if duration < self.min_clip_seconds or len(frames) < 2:
            self.events_discarded += 1
            logger.info(
                "Event on %s discarded: duration %.2fs < min %.2fs (%d frames)",
                self.stream_name,
                duration,
                self.min_clip_seconds,
                len(frames),
            )
            return None

        relevant = [track.to_dict() for track in tracks if self.prompt.allows(track.class_id)]

        event = Event(
            event_id=uuid.uuid4().hex,
            stream_id=self.stream_id,
            stream_name=self.stream_name,
            started_at=started,
            ended_at=ended,
            created_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            frames=frames,
            peak_objects=self._peak_objects,
            trigger_prompt=self.prompt.prompt,
            trigger_classes=self.prompt.class_names,
            class_counts=dict(self._class_counts),
            tracks=relevant,
            close_reason="frame_cap" if self._truncated else reason,
            fps=self.fps,
            frame_width=self.frame_width,
            frame_height=self.frame_height,
        )
        self.events_emitted += 1
        logger.info(
            "Event %s closed on %s: %.2fs, %d frames, peak %d objects (%s)",
            event.event_id[:8],
            self.stream_name,
            event.duration,
            event.frame_count,
            event.peak_objects,
            event.close_reason,
        )
        return event
