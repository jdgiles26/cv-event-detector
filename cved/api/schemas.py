"""Request and response models.

The pipeline and stream shapes are kept byte-compatible with the previous API so
existing callers — the NVIDIA VSS alert bridge, the CV UI container and the
``compose.yaml`` health checks — continue to work without modification. New
capabilities are added as new endpoints rather than by changing these.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --------------------------------------------------------------------- shared
class CVParams(BaseModel):
    """Detection parameters, named as the open-vocabulary pipeline named them."""

    model_config = ConfigDict(extra="ignore")

    gdinoprompt: str | None = Field(
        default=None, description="Dot-separated target classes, e.g. 'person . car'."
    )
    gdinothreshold: float | None = Field(default=None, ge=0.0, le=1.0)
    gdino_rois: list[Any] | None = Field(
        default=None,
        description="Regions of interest: [x1,y1,x2,y2] rectangles or [[x,y],...] polygons.",
    )
    overlay: bool | None = Field(default=None)


# ------------------------------------------------------------------ pipelines
class PipelineParamsModel(BaseModel):
    """Event thresholds for one pipeline.

    Each field is optional: an omitted field inherits the service's configured
    value rather than a hardcoded constant, so ``CVED_MIN_EVENT_OBJECTS`` and
    the clip-duration settings govern a pipeline the caller did not tune. An
    explicitly supplied value always wins, including zero.
    """

    model_config = ConfigDict(extra="ignore")

    min_clip_duration: float | None = Field(default=None, ge=0, le=3600)
    max_clip_duration: float | None = Field(default=None, gt=0, le=3600)
    frame_skip_interval: int | None = Field(default=None, ge=0, le=120)
    minimum_detection_threshold: int | None = Field(default=None, ge=1, le=100)

    def resolve(self, defaults: Any) -> dict[str, Any]:
        """Merge the supplied values over ``defaults`` (a ``PipelineParams``)."""
        return {
            name: getattr(defaults, name) if value is None else value
            for name, value in (
                ("min_clip_duration", self.min_clip_duration),
                ("max_clip_duration", self.max_clip_duration),
                ("frame_skip_interval", self.frame_skip_interval),
                ("minimum_detection_threshold", self.minimum_detection_threshold),
            )
        }


class CreatePipelineRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=200)
    endpoint_url: str | None = None
    config: str | None = None
    type: str = "object_detection"
    params: PipelineParamsModel = Field(default_factory=PipelineParamsModel)


class CreatePipelineResponse(BaseModel):
    id: str
    status: str
    message: str
    created_at: str | None = None
    error_code: int | None = None
    error_details: str | None = None


class DeletePipelineRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pipeline_id: str = Field(min_length=1)


# -------------------------------------------------------------------- streams
class AddStreamRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str = Field(default="1.0", description="API version, e.g. '1.0'.")
    timestamp: str | None = None
    stream_url: str = Field(min_length=1, description="File path or RTSP/HTTP URL.")
    pipeline_id: str = Field(min_length=1)
    output_folder: str | None = None
    sensor_id: str | None = None
    stream_name: str | None = None
    processing_state: str | None = None
    cv_params: CVParams | None = None
    loop_source: bool = Field(default=False, description="Restart a file source on completion.")

    @field_validator("stream_url")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("stream_url must not be blank")
        return value.strip()


class EventOutput(BaseModel):
    event_type: str | None = None
    clip: str | None = None
    metadata: str | None = None


class AddStreamResponse(BaseModel):
    stream_id: str
    pipeline_id: str
    status: str
    processing_state: str
    message: str
    timestamp: str
    error_code: int | None = None
    error_details: str | None = None
    events: list[EventOutput] = Field(default_factory=list)


class RemoveStreamRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stream_id: str = Field(min_length=1)
    version: str | None = None


class RemoveStreamResponse(BaseModel):
    stream_id: str
    status: str
    message: str
    timestamp: str
    error_code: int | None = None
    error_details: str | None = None


# --------------------------------------------------------------------- events
class EventQuery(BaseModel):
    """Validated query parameters for the event list endpoint."""

    model_config = ConfigDict(extra="ignore")

    stream_id: str | None = None
    review_status: str | None = None
    class_name: str | None = None
    since: str | None = None
    until: str | None = None
    min_objects: int | None = Field(default=None, ge=1)
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)
    order: Literal["asc", "desc"] = "desc"


class EventListResponse(BaseModel):
    status: str = "success"
    total: int
    limit: int
    offset: int
    events: list[dict[str, Any]]


class ReviewRequest(BaseModel):
    """Trigger or re-trigger review of a stored event."""

    model_config = ConfigDict(extra="ignore")

    force: bool = Field(default=False, description="Review again even if a verdict already exists.")


class ReviewResponse(BaseModel):
    event_id: str
    status: str
    verdict: dict[str, Any] | None = None
    model: str | None = None
    latency_ms: int | None = None
    attempts: int = 0
    error: str | None = None


# --------------------------------------------------------------------- system
class HealthResponse(BaseModel):
    status: str
    version: str
    detector: dict[str, Any]
    streams: dict[str, Any]
    events: dict[str, Any]
    review: dict[str, Any]
    uptime_seconds: float
