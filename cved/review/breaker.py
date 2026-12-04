"""Async circuit breaker.

A local model server is a single process that can be restarted, swapped or
simply overwhelmed. Without a breaker, every event in a burst waits for its own
timeout and the detection pipeline is held hostage by an unavailable reviewer.
After ``threshold`` consecutive failures the breaker opens and calls fail fast
until ``reset_seconds`` have passed, then one trial call decides whether to
close it again.
"""

from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum

logger = logging.getLogger(__name__)


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when a call is rejected because the breaker is open."""


class CircuitBreaker:
    """Consecutive-failure circuit breaker with a half-open trial state."""

    def __init__(
        self,
        *,
        threshold: int = 5,
        reset_seconds: float = 60.0,
        name: str = "reviewer",
    ) -> None:
        self.threshold = max(1, threshold)
        self.reset_seconds = max(0.0, reset_seconds)
        self.name = name

        self._failures = 0
        self._opened_at = 0.0
        self._state = BreakerState.CLOSED
        self._lock = asyncio.Lock()

        self.total_failures = 0
        self.total_rejections = 0
        self.total_successes = 0

    @property
    def state(self) -> BreakerState:
        return self._state

    def snapshot(self) -> dict[str, object]:
        return {
            "name": self.name,
            "state": self._state.value,
            "consecutive_failures": self._failures,
            "threshold": self.threshold,
            "reset_seconds": self.reset_seconds,
            "total_failures": self.total_failures,
            "total_rejections": self.total_rejections,
            "total_successes": self.total_successes,
            "seconds_until_retry": self.seconds_until_retry(),
        }

    def seconds_until_retry(self) -> float:
        if self._state is not BreakerState.OPEN:
            return 0.0
        remaining = self.reset_seconds - (time.monotonic() - self._opened_at)
        return max(0.0, round(remaining, 2))

    async def acquire(self) -> None:
        """Raise :class:`CircuitOpenError` when the breaker is open."""
        async with self._lock:
            if self._state is BreakerState.OPEN:
                if time.monotonic() - self._opened_at >= self.reset_seconds:
                    self._state = BreakerState.HALF_OPEN
                    logger.info("Circuit '%s' half-open; allowing a trial call.", self.name)
                else:
                    self.total_rejections += 1
                    raise CircuitOpenError(
                        f"circuit '{self.name}' is open; retry in {self.seconds_until_retry()}s"
                    )

    async def record_success(self) -> None:
        async with self._lock:
            if self._state is not BreakerState.CLOSED:
                logger.info("Circuit '%s' closed after a successful call.", self.name)
            self._failures = 0
            self._state = BreakerState.CLOSED
            self.total_successes += 1

    async def record_failure(self) -> None:
        async with self._lock:
            self._failures += 1
            self.total_failures += 1
            if self._state is BreakerState.HALF_OPEN or self._failures >= self.threshold:
                if self._state is not BreakerState.OPEN:
                    logger.warning(
                        "Circuit '%s' opened after %d consecutive failures; "
                        "pausing calls for %.0fs.",
                        self.name,
                        self._failures,
                        self.reset_seconds,
                    )
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()

    async def reset(self) -> None:
        async with self._lock:
            self._failures = 0
            self._state = BreakerState.CLOSED
