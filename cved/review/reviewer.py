"""Event adjudication by a local vision-language model.

``VSS_SERVER_URL`` existed in the previous implementation but was never read,
so no event was ever reviewed: every motion trigger was reported as a finding.
This module closes that loop with a locally hosted open-source model, so the
second-stage review runs on the same machine as detection and nothing leaves
the host.

Reliability properties, all enforced here rather than left to the caller:

* bounded retries (hard capped at three) with exponential backoff and jitter,
* a circuit breaker so an unavailable model server cannot stall detection,
* schema validation of every reply before it is persisted,
* a bounded worker pool so a burst of events cannot spawn unbounded work.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..store.sqlite_store import ReviewStatus
from .breaker import CircuitBreaker, CircuitOpenError
from .client import ChatCompletion, LlmTransportError, VisionLlmClient
from .schema import RESPONSE_SCHEMA_HINT, ReviewError, ReviewVerdict, parse_verdict

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a security-video reviewer. You are shown still frames sampled from "
    "a short clip that an object detector flagged. Decide whether the clip really "
    "shows the described activity, or whether the detector was wrong.\n"
    "Judge only what is visible. Do not speculate about what happens off camera "
    "or before and after the clip. If the frames are too dark, blurred or "
    "ambiguous to tell, say so and set a low confidence.\n"
    "Reply with a single JSON object and no other text."
)

_BASE_BACKOFF = 1.5
_MAX_BACKOFF = 12.0


@dataclass(slots=True)
class ReviewOutcome:
    """The result of attempting to review one event."""

    status: ReviewStatus
    verdict: ReviewVerdict | None = None
    model: str | None = None
    latency_ms: int | None = None
    attempts: int = 0
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def confirmed(self) -> bool:
        return self.status is ReviewStatus.CONFIRMED

    def verdict_payload(self) -> dict[str, Any] | None:
        if self.verdict is None:
            return {"error": self.error} if self.error else None
        payload = self.verdict.model_dump()
        payload["attempts"] = self.attempts
        return payload


def build_user_prompt(context: dict[str, Any]) -> str:
    """Compose the per-event instruction given to the reviewer."""
    counts = context.get("class_counts") or {}
    counts_text = (
        ", ".join(f"{count}x {name}" for name, count in sorted(counts.items())) or "none recorded"
    )
    zones = context.get("zones") or []
    zone_text = (
        f"\nThe operator restricted attention to these regions: {', '.join(zones)}."
        if zones
        else ""
    )
    return (
        f"A detector flagged {context.get('duration_seconds', 0):.1f} seconds of video "
        f"from camera '{context.get('stream_name', 'unknown')}'.\n"
        f"Alert condition: at least {context.get('min_objects', 1)} of "
        f"[{context.get('trigger_classes', 'object')}] present at once.\n"
        f"Peak simultaneous count: {context.get('peak_objects', 0)}.\n"
        f"Detector object tally: {counts_text}."
        f"{zone_text}\n\n"
        f"You are given {context.get('frame_count', 0)} frames sampled across the clip, "
        "in chronological order.\n\n"
        f"Respond with exactly this JSON shape:\n{RESPONSE_SCHEMA_HINT}"
    )


class EventReviewer:
    """Reviews events with a local VLM, with retries and a circuit breaker."""

    def __init__(
        self,
        client: VisionLlmClient,
        *,
        max_retries: int = 3,
        breaker: CircuitBreaker | None = None,
        concurrency: int = 1,
        backoff_base: float = _BASE_BACKOFF,
        backoff_max: float = _MAX_BACKOFF,
    ) -> None:
        self.client = client
        # Three is the ceiling: beyond that a failing reviewer is a problem to
        # surface, not to paper over with more attempts.
        self.max_retries = max(0, min(int(max_retries), 3))
        self.breaker = breaker or CircuitBreaker()
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._backoff_base = max(1.0, float(backoff_base))
        self._backoff_max = max(0.0, float(backoff_max))

        self.reviews_attempted = 0
        self.reviews_confirmed = 0
        self.reviews_rejected = 0
        self.reviews_failed = 0

    # ------------------------------------------------------------------ public
    def snapshot(self) -> dict[str, Any]:
        return {
            "model": self.client.model,
            "base_url": self.client.base_url,
            "max_retries": self.max_retries,
            "attempted": self.reviews_attempted,
            "confirmed": self.reviews_confirmed,
            "rejected": self.reviews_rejected,
            "failed": self.reviews_failed,
            "breaker": self.breaker.snapshot(),
        }

    async def review(
        self,
        keyframes: Sequence[bytes],
        context: dict[str, Any],
    ) -> ReviewOutcome:
        """Adjudicate one event.

        Never raises: every failure mode is reported as a status so the event is
        still stored, flagged as unreviewed rather than lost.
        """
        if not keyframes:
            return ReviewOutcome(status=ReviewStatus.UNAVAILABLE, error="no keyframes available")

        async with self._semaphore:
            return await self._review_with_retries(keyframes, context)

    # ----------------------------------------------------------------- private
    async def _review_with_retries(
        self, keyframes: Sequence[bytes], context: dict[str, Any]
    ) -> ReviewOutcome:
        self.reviews_attempted += 1
        user_prompt = build_user_prompt(context)
        attempts = 0
        last_error: str | None = None
        retryable = True

        while attempts <= self.max_retries:
            attempts += 1
            try:
                await self.breaker.acquire()
            except CircuitOpenError as exc:
                self.reviews_failed += 1
                return ReviewOutcome(
                    status=ReviewStatus.UNAVAILABLE,
                    attempts=attempts - 1,
                    error=str(exc),
                )

            try:
                completion = await self.client.complete(
                    system=SYSTEM_PROMPT,
                    user_text=user_prompt,
                    images=list(keyframes),
                    # Constrain decoding to the verdict shape where the server
                    # can. The prompt asks for it too, because not every
                    # server honours this -- but where it is honoured, a
                    # malformed verdict stops being possible instead of
                    # costing three attempts.
                    json_schema=ReviewVerdict.model_json_schema(),
                    schema_name="review_verdict",
                )
                verdict = parse_verdict(completion.content)
            except LlmTransportError as exc:
                last_error, retryable = str(exc), exc.retryable
                await self.breaker.record_failure()
                logger.warning(
                    "Review attempt %d/%d failed: %s",
                    attempts,
                    self.max_retries + 1,
                    last_error,
                )
            except ReviewError as exc:
                # The server answered but the content was unusable. Worth one
                # more try: local models are often fine on a second pass.
                last_error, retryable = f"invalid response: {exc}", True
                await self.breaker.record_failure()
                logger.warning(
                    "Review attempt %d/%d returned unusable content: %s",
                    attempts,
                    self.max_retries + 1,
                    exc,
                )
            except Exception as exc:  # defensive: never kill the pipeline
                last_error, retryable = f"unexpected error: {exc}", False
                await self.breaker.record_failure()
                logger.exception("Unexpected reviewer failure")
            else:
                await self.breaker.record_success()
                return self._finalise(verdict, completion, attempts)

            if not retryable or attempts > self.max_retries:
                break
            await asyncio.sleep(self._backoff(attempts))

        self.reviews_failed += 1
        return ReviewOutcome(status=ReviewStatus.ERROR, attempts=attempts, error=last_error)

    def _finalise(
        self, verdict: ReviewVerdict, completion: ChatCompletion, attempts: int
    ) -> ReviewOutcome:
        if verdict.event_confirmed:
            status = ReviewStatus.CONFIRMED
            self.reviews_confirmed += 1
        elif verdict.confidence < 0.4:
            # Declining to confirm with low confidence is not a rejection.
            status = ReviewStatus.INCONCLUSIVE
        else:
            status = ReviewStatus.REJECTED
            self.reviews_rejected += 1

        return ReviewOutcome(
            status=status,
            verdict=verdict,
            model=completion.model,
            latency_ms=completion.latency_ms,
            attempts=attempts,
            usage=completion.usage,
        )

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with jitter, capped."""
        delay = min(self._backoff_base**attempt, self._backoff_max)
        return delay * (0.5 + random.random() / 2.0)


def context_from_event(
    event: Any, *, min_objects: int, zones: Sequence[str] = ()
) -> dict[str, Any]:
    """Build the reviewer context dictionary from a closed event."""
    return {
        "stream_name": event.stream_name,
        "duration_seconds": event.duration,
        "peak_objects": event.peak_objects,
        "class_counts": event.class_counts,
        "trigger_classes": ", ".join(event.trigger_classes[:12]),
        "frame_count": event.frame_count,
        "min_objects": min_objects,
        "zones": list(zones),
    }
