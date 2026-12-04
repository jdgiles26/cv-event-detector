"""Structured review contract.

The reviewer is a local vision-language model, and local models are far less
obedient about output format than hosted ones. Everything it returns is
therefore parsed and validated against these Pydantic v2 models before it can
reach the store or the console: a malformed reply becomes a retry, never a
silently corrupt record.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
)

Severity = Literal["none", "low", "medium", "high", "critical"]

# Local models habitually wrap JSON in prose or a ```json fence.
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

#: Truncation limits for the free-text fields, matching their max_length.
_PROSE_LIMITS = {"summary": 600, "rationale": 2000, "false_positive_reason": 600}


class ReviewVerdict(BaseModel):
    """A reviewer's adjudication of one detected event."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    event_confirmed: bool = Field(
        description="True when the footage genuinely shows the triggering activity."
    )
    confidence: float = Field(
        default=0.5, ge=0.0, le=1.0, description="The reviewer's own confidence."
    )
    severity: Severity = Field(default="low")
    summary: str = Field(default="", max_length=600)
    objects_seen: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=2000)
    false_positive_reason: str | None = Field(default=None, max_length=600)

    @field_validator("summary", "rationale", "false_positive_reason", mode="before")
    @classmethod
    def _coerce_prose(cls, value: Any, info: ValidationInfo) -> Any:
        """Accept whatever a small local model puts in a free-text field.

        Models in the few-hundred-million-parameter range quite often echo the
        requested schema back as a nested object, or answer with a list of
        sentences. The decision fields stay strict, but losing an otherwise
        usable verdict over the shape of a prose field is the wrong trade: the
        value is flattened to text and truncated to the field's limit instead.
        """
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            flattened = " ".join(
                item if isinstance(item, str) else json.dumps(item, default=str) for item in value
            )
        elif isinstance(value, dict):
            flattened = json.dumps(value, default=str)
        else:
            flattened = str(value)
        return flattened[: _PROSE_LIMITS.get(info.field_name or "", 600)]

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: Any) -> Any:
        """Accept 0-100 percentages and numeric strings."""
        if isinstance(value, str):
            cleaned = value.strip().rstrip("%")
            try:
                value = float(cleaned)
            except ValueError:
                return 0.5
        if isinstance(value, (int, float)) and value > 1.0:
            return min(float(value) / 100.0, 1.0)
        return value

    @field_validator("severity", mode="before")
    @classmethod
    def _normalise_severity(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return "low"
        lowered = value.strip().lower()
        aliases = {
            "": "none",
            "n/a": "none",
            "informational": "low",
            "info": "low",
            "minor": "low",
            "moderate": "medium",
            "med": "medium",
            "major": "high",
            "severe": "critical",
            "urgent": "critical",
        }
        lowered = aliases.get(lowered, lowered)
        return lowered if lowered in {"none", "low", "medium", "high", "critical"} else "low"

    @field_validator("objects_seen", mode="before")
    @classmethod
    def _coerce_objects(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in re.split(r"[,;]", value) if part.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return []

    @field_validator("event_confirmed", mode="before")
    @classmethod
    def _coerce_confirmed(cls, value: Any) -> Any:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "y", "confirmed", "1"}:
                return True
            if lowered in {"false", "no", "n", "rejected", "0"}:
                return False
        return value


class ReviewError(RuntimeError):
    """Raised when a reviewer response cannot be used."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply.

    Handles bare JSON, fenced JSON and JSON embedded in commentary. Raises
    :class:`ReviewError` when nothing parseable is present, which the caller
    treats as a retryable condition.
    """
    if not text or not text.strip():
        raise ReviewError("empty response")

    candidates: list[str] = []
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            pass
        else:
            if isinstance(parsed, dict):
                return parsed

    # Brace matching, for replies with leading or trailing prose.
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : index + 1])
                    except ValueError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)

    raise ReviewError(f"no JSON object in response: {text[:200]!r}")


def parse_verdict(text: str) -> ReviewVerdict:
    """Parse and validate a reviewer reply into a :class:`ReviewVerdict`.

    A reply that parses as JSON but does not satisfy the contract is reported as
    a :class:`ReviewError`, the same as unparseable text: in both cases the
    server answered and the content cannot be used, which the reviewer treats as
    retryable. Letting a ``ValidationError`` escape instead landed in the
    reviewer's defensive catch-all and was marked non-retryable, so one badly
    shaped reply lost the review outright.
    """
    payload = extract_json_object(text)
    try:
        return ReviewVerdict.model_validate(payload)
    except ValidationError as exc:
        raise ReviewError(f"reply did not satisfy the verdict schema: {exc}") from exc


# The response shape is described in the prompt as well as requested via the
# API's JSON mode, because small local models follow an in-prompt schema far
# more reliably than they follow a response_format flag alone.
RESPONSE_SCHEMA_HINT = """{
  "event_confirmed": true,
  "confidence": 0.0,
  "severity": "none|low|medium|high|critical",
  "summary": "one sentence describing what is actually visible",
  "objects_seen": ["person", "car"],
  "rationale": "why you reached this conclusion",
  "false_positive_reason": "only when event_confirmed is false, else null"
}"""
