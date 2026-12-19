"""Application state container and request-scoped dependencies."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import (
    APIKeyHeader,
    APIKeyQuery,
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from ..bus import EventBus
from ..config import Settings
from ..manager import PipelineRegistry, StreamManager
from ..review.breaker import CircuitBreaker
from ..review.client import VisionLlmClient
from ..review.reviewer import EventReviewer
from ..store.sqlite_store import EventStore
from ..telemetry.metrics import Metrics, get_metrics

logger = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer = HTTPBearer(auto_error=False)
# A browser cannot set headers on an EventSource connection or an <img> src, so
# the console falls back to this for exactly those requests. CVED_API_KEY_ALLOW_QUERY
# turns it off where full URLs end up in proxy logs.
_api_key_query = APIKeyQuery(name="api_key", auto_error=False)


@dataclass(slots=True)
class AppState:
    """Everything the request handlers need, assembled once at startup."""

    settings: Settings
    store: EventStore
    bus: EventBus
    metrics: Metrics
    manager: StreamManager
    pipelines: PipelineRegistry
    reviewer: EventReviewer | None
    llm_client: VisionLlmClient | None
    started_at: float

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def shutdown(self) -> None:
        self.manager.shutdown()
        self.store.close()


def build_state(settings: Settings) -> AppState:
    """Construct application state from settings."""
    settings.ensure_directories()
    metrics = get_metrics()
    store = EventStore(settings.db_path or (settings.output_dir / "events.db"))
    bus = EventBus()

    llm_client: VisionLlmClient | None = None
    reviewer: EventReviewer | None = None
    if settings.review_enabled:
        llm_client = VisionLlmClient(
            settings.llm_base_url,
            api_key=(settings.llm_api_key.get_secret_value() if settings.llm_api_key else None),
            model=settings.llm_vision_model,
            timeout=settings.review_timeout_seconds,
        )
        reviewer = EventReviewer(
            llm_client,
            max_retries=settings.review_max_retries,
            breaker=CircuitBreaker(
                threshold=settings.review_breaker_threshold,
                reset_seconds=settings.review_breaker_reset_seconds,
            ),
            concurrency=settings.review_concurrency,
        )
        logger.info(
            "Event review enabled: model=%s at %s",
            settings.llm_vision_model,
            settings.llm_base_url,
        )
    else:
        logger.info(
            "Event review disabled. Set CVED_REVIEW_ENABLED=true with a local "
            "OpenAI-compatible server (Ollama, llama.cpp, vLLM) to enable it."
        )

    manager = StreamManager(settings, store=store, reviewer=reviewer, metrics=metrics, bus=bus)
    pipelines = PipelineRegistry(settings)
    pipelines.ensure_default()

    return AppState(
        settings=settings,
        store=store,
        bus=bus,
        metrics=metrics,
        manager=manager,
        pipelines=pipelines,
        reviewer=reviewer,
        llm_client=llm_client,
        started_at=time.monotonic(),
    )


def get_state(request: Request) -> AppState:
    """Fetch the application state attached to the running app."""
    state: AppState | None = getattr(request.app.state, "cved", None)
    if state is None:  # pragma: no cover - set during lifespan
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="application state is not initialised",
        )
    return state


async def require_api_key(
    state: AppState = Depends(get_state),
    header_key: str | None = Depends(_api_key_header),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    query_key: str | None = Depends(_api_key_query),
) -> None:
    """Guard every ``/api/*`` route when ``CVED_API_KEY`` is configured.

    This is attached at router level, so it covers reads as well as writes. It
    has to: the reads are the ones that serve recorded footage, live frames and
    the effective configuration. Guarding only the mutating routes left a
    configured deployment handing out clips to anyone who could reach the port.

    ``/health``, ``/ready`` and ``/metrics`` are on a router without this
    dependency, so an orchestrator can still probe an authenticated service.

    No key configured means the service is open, which is the right default for
    a laptop but must be set before exposing the service publicly.
    """
    if state.settings.api_key is None:
        return

    expected = state.settings.api_key.get_secret_value()
    presented = header_key or (credentials.credentials if credentials else None)
    if presented is None and state.settings.api_key_allow_query:
        presented = query_key
    if presented and _constant_time_equals(presented, expected):
        return

    # The accepted forms differ with the configuration, so say which ones are
    # actually on: an operator who has turned the query parameter off should
    # not be told to try it, and one who has it on should know it exists,
    # because <img> and EventSource have no other way to authenticate.
    accepted = "a valid X-API-Key header or bearer token is required"
    if state.settings.api_key_allow_query:
        accepted += " (or an api_key query parameter)"
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=accepted,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _constant_time_equals(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def describe_runtime(state: AppState) -> dict[str, Any]:
    """Runtime summary for ``/health`` and the console header."""
    detector_info: dict[str, Any] = {"configured": state.settings.detector}
    try:
        detector = state.manager.detector_for()
        detector_info.update(
            {
                "name": getattr(detector, "name", "unknown"),
                "providers": getattr(detector, "providers", []),
                "input_size": list(getattr(detector, "input_size", ())),
                "loaded": True,
            }
        )
    except Exception as exc:
        detector_info.update({"loaded": False, "error": str(exc)})
    return detector_info
