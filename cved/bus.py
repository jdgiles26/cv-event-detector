"""Thread-safe publish/subscribe for live updates.

The stream workers run in their own threads while the API serves Server-Sent
Events from the asyncio loop, so publishing has to cross that boundary. Each
subscriber gets a bounded queue: a browser tab that stops reading drops its
oldest updates instead of growing the producer's memory without limit.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_MAXSIZE = 100


class EventBus:
    """Fan-out of JSON-serialisable updates to any number of subscribers."""

    def __init__(self, *, maxsize: int = _DEFAULT_MAXSIZE) -> None:
        self.maxsize = maxsize
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self.published = 0
        self.dropped = 0

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Record the loop that worker threads should publish onto."""
        self._loop = loop or asyncio.get_running_loop()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    # --------------------------------------------------------------- publishing
    def publish_threadsafe(self, payload: dict[str, Any]) -> None:
        """Publish from any thread. Safe to call before a loop is bound."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        # RuntimeError: the loop shut down between the check above and this call.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._publish_now, payload)

    def _publish_now(self, payload: dict[str, Any]) -> None:
        self.published += 1
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                self.dropped += 1
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(payload)

    async def publish(self, payload: dict[str, Any]) -> None:
        """Publish from the event loop."""
        self._publish_now(payload)

    # -------------------------------------------------------------- subscribing
    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        """Yield a queue receiving every update published while subscribed."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.maxsize)
        async with self._lock:
            self._subscribers.add(queue)
        try:
            yield queue
        finally:
            async with self._lock:
                self._subscribers.discard(queue)

    def snapshot(self) -> dict[str, Any]:
        return {
            "subscribers": self.subscriber_count,
            "published": self.published,
            "dropped": self.dropped,
        }
