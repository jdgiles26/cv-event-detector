"""Second-stage event review by a locally hosted open-source vision model."""

from __future__ import annotations

from .breaker import BreakerState, CircuitBreaker, CircuitOpenError
from .client import ChatCompletion, LlmTransportError, VisionLlmClient, encode_image_data_url
from .reviewer import (
    SYSTEM_PROMPT,
    EventReviewer,
    ReviewOutcome,
    build_user_prompt,
    context_from_event,
)
from .schema import (
    RESPONSE_SCHEMA_HINT,
    ReviewError,
    ReviewVerdict,
    extract_json_object,
    parse_verdict,
)

__all__ = [
    "RESPONSE_SCHEMA_HINT",
    "SYSTEM_PROMPT",
    "BreakerState",
    "ChatCompletion",
    "CircuitBreaker",
    "CircuitOpenError",
    "EventReviewer",
    "LlmTransportError",
    "ReviewError",
    "ReviewOutcome",
    "ReviewVerdict",
    "VisionLlmClient",
    "build_user_prompt",
    "context_from_event",
    "encode_image_data_url",
    "extract_json_object",
    "parse_verdict",
]
