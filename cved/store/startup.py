"""Reconciliation performed once, when the service starts.

Two pieces of the store's contract were previously never exercised in
production: ``pending_reviews()`` had no caller, and ``prune()`` had no caller.
The first meant a restart left events stuck at ``pending`` forever, which
contradicts the documented ``pending -> confirmed | rejected | failed``
transition; the second meant the table and the clip files grew without bound on
any camera left running.

Both are reconciled here, at startup, where the state is known and no worker is
competing for the store.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .retention import apply_retention
from .sqlite_store import EventStore, ReviewStatus

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..review.reviewer import EventReviewer

logger = logging.getLogger(__name__)

#: A restart cannot be distinguished from a crash mid-review, so an event whose
#: keyframes are gone is closed out with this rather than left pending.
INTERRUPTED = "review did not finish before the service restarted"

#: Bounded so a database with thousands of stranded rows cannot stall startup.
MAX_RESUMED = 200


@dataclass(slots=True)
class ResumableReview:
    """One event that can be re-reviewed because its keyframes still exist."""

    event_id: str
    keyframes: list[bytes]
    context: dict[str, Any]


@dataclass(slots=True)
class PendingResolution:
    """What :func:`resolve_pending_reviews` did, and what is left to await."""

    resumable: list[ResumableReview] = field(default_factory=list)
    failed: int = 0

    @property
    def total(self) -> int:
        return len(self.resumable) + self.failed


def resolve_pending_reviews(store: EventStore, reviewer: EventReviewer | None) -> PendingResolution:
    """Re-run or close out every event left at ``pending`` by a previous run.

    An event whose keyframes are still on disk is handed back for re-review when
    review is enabled; otherwise it is marked ``failed`` with an explanation, so
    an operator never sees a permanently-pending event.

    Synchronous on purpose: the caller owns the event loop and awaits the
    returned work, which keeps this testable without one.
    """
    stranded = store.pending_reviews(limit=MAX_RESUMED)
    if not stranded:
        return PendingResolution()

    resolution = PendingResolution()
    for record in stranded:
        keyframes = _read_keyframes(record.keyframe_paths)
        if reviewer is not None and keyframes:
            resolution.resumable.append(
                ResumableReview(
                    event_id=record.event_id,
                    keyframes=keyframes,
                    context=_context(record),
                )
            )
            continue

        reason = (
            INTERRUPTED if reviewer is not None else f"{INTERRUPTED} and review is now disabled"
        )
        # UNAVAILABLE, not ERROR: the model never got the chance to answer, so
        # this is "could not be reviewed", which is what the reviewer itself
        # reports when it has no keyframes to send.
        store.set_review(
            record.event_id,
            status=ReviewStatus.UNAVAILABLE,
            verdict={"error": reason},
        )
        resolution.failed += 1

    if resolution.failed:
        logger.info("Closed out %d event(s) left pending by a previous run", resolution.failed)
    if resolution.resumable:
        logger.info("Re-queued %d interrupted review(s)", len(resolution.resumable))
    return resolution


async def run_resumed_reviews(
    store: EventStore, reviewer: EventReviewer, resumable: list[ResumableReview]
) -> None:
    """Re-review the events a restart interrupted, recording each outcome."""
    for item in resumable:
        outcome = await reviewer.review(item.keyframes, item.context)
        store.set_review(
            item.event_id,
            status=outcome.status,
            verdict=outcome.verdict.model_dump() if outcome.verdict else None,
            model=outcome.model,
            latency_ms=outcome.latency_ms,
        )


def apply_startup_retention(store: EventStore, keep: int) -> int:
    """Enforce ``CVED_EVENT_RETENTION`` once at startup."""
    return apply_retention(store, keep=keep)


def _read_keyframes(paths: list[str]) -> list[bytes]:
    frames: list[bytes] = []
    for raw in paths:
        try:
            frames.append(Path(raw).read_bytes())
        except OSError:
            # A keyframe removed by retention or by hand is not an error; the
            # event simply cannot be re-reviewed, so none of them are used.
            return []
    return frames


def _context(record: Any) -> dict[str, Any]:
    """The reviewer context, rebuilt from a stored row.

    ``context_from_event`` works on a live ``Event``; a resumed review has only
    the persisted record, so the same keys are assembled from it.
    """
    context: dict[str, Any] = {
        "stream_name": record.stream_name,
        "duration_seconds": record.duration_seconds,
        "peak_objects": record.peak_objects,
        "class_counts": record.class_counts,
        # build_user_prompt reads `trigger_classes`, not `trigger_prompt`.
        # Passing the latter left every resumed review described to the model
        # as being about "[object]".
        "trigger_classes": record.trigger_prompt or ", ".join(record.class_counts),
        # Likewise `frame_count`: omitting it told the model it had been given
        # 0 frames while the keyframes were in fact attached.
        "frame_count": record.frame_count,
        "zones": [],
        "resumed_after_restart": True,
    }

    # `min_objects` is deliberately absent. The configured threshold is not
    # stored on the event row, and the obvious stand-in -- the peak the event
    # reached -- renders as "at least N present at once" immediately above
    # "Peak simultaneous count: N", a condition satisfied by construction that
    # argues the model into confirming. build_user_prompt falls back to 1,
    # which understates the gate but states nothing false. Persisting the
    # threshold would let a resumed review restate it exactly; that needs a
    # column on `events` and a field on `Event`, so it is left out of a change
    # about restart reconciliation.
    return context
