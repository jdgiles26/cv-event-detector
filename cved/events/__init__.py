"""Event detection lifecycle, clip writing and region-of-interest zones."""

from __future__ import annotations

from .clip import ClipArtifacts, ClipWriteError, build_metadata, select_keyframes, write_event
from .engine import EngineState, Event, EventEngine, FrameRecord
from .zones import Zone, ZoneSet

__all__ = [
    "ClipArtifacts",
    "ClipWriteError",
    "EngineState",
    "Event",
    "EventEngine",
    "FrameRecord",
    "Zone",
    "ZoneSet",
    "build_metadata",
    "select_keyframes",
    "write_event",
]
