"""Typed application settings.

Every value is overridable through a ``CVED_``-prefixed environment variable.
Where the pre-existing deployment used a different name (``OUTPUT_FOLDER``,
``CLIP_CACHE_PRE_EV_TIME``, ...), that name is still accepted so existing
``compose.yaml`` files and launch scripts keep working unchanged.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Legacy NVIDIA deployment expressed clip padding in nanoseconds in some places
# and seconds in others. Anything implausibly large is treated as nanoseconds.
_NANOSECOND_HEURISTIC = 1_000


def _default_weights_dir() -> Path:
    """Weight cache directory, honouring the legacy NGC cache location."""
    legacy = Path.home() / ".via" / "ngc_model_cache" / "cv_models"
    if legacy.is_dir():
        return legacy
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "cved" / "models"


class Settings(BaseSettings):
    """Runtime configuration for the CV Event Detector."""

    model_config = SettingsConfigDict(
        env_prefix="CVED_",
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
        # Fields carrying a validation_alias (for legacy variable names) would
        # otherwise be settable only by that alias, so Settings(output_dir=...)
        # from code would silently fall back to the default.
        populate_by_name=True,
    )

    # ---------------------------------------------------------------- server
    host: str = "0.0.0.0"
    port: int = Field(
        default=8000,
        # 8000 is also the default port the exe.dev HTTPS proxy forwards to.
        validation_alias=AliasChoices("CVED_PORT", "PORT", "NV_CV_EVENT_DETECTOR_API_PORT"),
    )
    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "When set, every /api/* route requires 'X-API-Key' or a bearer token. "
            "/health, /ready and /metrics stay open so an orchestrator can probe them."
        ),
    )
    api_key_allow_query: bool = Field(
        default=True,
        description=(
            "Also accept the key as an 'api_key' query parameter. The console needs "
            "this for EventSource and <img> requests, which cannot set headers. Turn "
            "it off behind a proxy that logs full URLs."
        ),
    )
    # NoDecode: pydantic-settings would otherwise try to JSON-decode a list
    # field read from the environment and raise before the splitting
    # validator below ever runs, so "CVED_CORS_ORIGINS=a,b" failed at boot.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])

    # ----------------------------------------------------------------- paths
    output_dir: Path = Field(
        default=Path("/tmp/via/output"),
        validation_alias=AliasChoices("CVED_OUTPUT_DIR", "OUTPUT_FOLDER"),
    )
    weights_dir: Path = Field(default_factory=_default_weights_dir)
    db_path: Path | None = Field(
        default=None,
        description="SQLite event store path. Defaults to '<output_dir>/events.db'.",
    )

    # -------------------------------------------------------------- detector
    detector: str = Field(
        default="yolox-nano",
        description="Registered detector name, or 'onnx:/path/to/model.onnx'.",
    )
    detector_providers: Annotated[list[str] | None, NoDecode] = Field(
        default=None,
        description="Explicit ONNX Runtime providers. None selects the best available.",
    )
    detector_intra_threads: int = Field(default=0, ge=0)
    conf_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_detections: int = Field(default=100, ge=1, le=1000)
    allow_weight_download: bool = Field(
        default=True,
        description="Allow fetching registered weights over the network on first use.",
    )

    # ----------------------------------------------------------------- events
    pre_event_seconds: float = Field(
        default=5.0,
        ge=0.0,
        validation_alias=AliasChoices("CVED_PRE_EVENT_SECONDS", "CLIP_CACHE_PRE_EV_TIME"),
    )
    post_event_seconds: float = Field(
        default=10.0,
        ge=0.0,
        validation_alias=AliasChoices("CVED_POST_EVENT_SECONDS", "CLIP_CACHE_POST_EV_TIME"),
    )
    min_event_objects: int = Field(default=3, ge=1)
    #: Seconds a tracked object must persist before it can trigger an event.
    #: 0 disables the gate, which is the default: a single frame is enough.
    min_dwell_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)
    min_clip_seconds: float = Field(default=1.0, ge=0.0)
    max_clip_seconds: float = Field(default=30.0, gt=0.0)
    event_cooldown_seconds: float = Field(default=3.0, ge=0.0)
    #: Newest events to keep. 0 keeps everything, which is right for a short
    #: investigation but lets a long-running camera fill the disk; set it on any
    #: deployment that runs unattended.
    event_retention: int = Field(default=0, ge=0)
    frame_stride: int = Field(
        default=0,
        ge=0,
        description="Process every (stride+1)-th frame. 0 processes every frame.",
    )
    overlay: bool = True
    preview_enabled: bool = True
    preview_max_width: int = Field(default=960, ge=160)

    # ----------------------------------------------------------------- review
    review_enabled: bool = Field(
        default=False,
        description="Send generated events to a local VLM for adjudication.",
    )
    llm_base_url: str = Field(
        default="http://localhost:11434/v1",
        validation_alias=AliasChoices("CVED_LLM_BASE_URL", "OPENAI_BASE_URL"),
        description="OpenAI-compatible base URL (Ollama, llama.cpp, vLLM, ...).",
    )
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("CVED_LLM_API_KEY", "OPENAI_API_KEY"),
    )
    llm_vision_model: str = Field(
        default="qwen2.5vl:3b",
        validation_alias=AliasChoices("CVED_LLM_VISION_MODEL", "VLM_MODEL"),
    )
    review_keyframes: int = Field(default=3, ge=1, le=16)
    review_timeout_seconds: float = Field(default=90.0, gt=0.0)
    review_max_retries: int = Field(
        default=3,
        ge=0,
        le=3,
        description="Hard-capped at 3 to prevent runaway retry loops.",
    )
    review_breaker_threshold: int = Field(default=5, ge=1)
    review_breaker_reset_seconds: float = Field(default=60.0, gt=0.0)
    review_concurrency: int = Field(default=1, ge=1, le=8)

    # ------------------------------------------------------------ observability
    metrics_enabled: bool = True
    otel_enabled: bool = Field(
        default=False,
        description="Emit OpenTelemetry spans. Requires OTEL_EXPORTER_OTLP_ENDPOINT.",
    )
    otel_service_name: str = "cv-event-detector"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = False

    # --------------------------------------------------------------- validators
    @field_validator("pre_event_seconds", "post_event_seconds", mode="before")
    @classmethod
    def _coerce_nanoseconds(cls, value: object) -> object:
        """Accept the legacy nanosecond form of the clip padding variables."""
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return value
        if numeric >= _NANOSECOND_HEURISTIC:
            return numeric / 1_000_000_000
        return numeric

    @field_validator("cors_origins", "detector_providers", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            items = [item.strip() for item in value.split(",") if item.strip()]
            return items or None
        return value

    @model_validator(mode="after")
    def _derive_paths(self) -> Settings:
        if self.db_path is None:
            object.__setattr__(self, "db_path", self.output_dir / "events.db")
        if self.max_clip_seconds < self.min_clip_seconds:
            msg = (
                f"max_clip_seconds ({self.max_clip_seconds}) must be >= "
                f"min_clip_seconds ({self.min_clip_seconds})"
            )
            raise ValueError(msg)
        return self

    # ------------------------------------------------------------------ helpers
    def ensure_directories(self) -> None:
        """Create the directories the process writes to."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def buffer_seconds(self) -> float:
        """Total seconds of frames that must be retained for clip assembly."""
        return self.pre_event_seconds + self.post_event_seconds


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Drop the cached settings. Used by tests that patch the environment."""
    get_settings.cache_clear()
