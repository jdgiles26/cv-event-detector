"""Pipeline and stream registries.

Holds the mutable server state that the API exposes: configured pipelines and
the workers processing streams. Detectors are cached and shared rather than
constructed per stream, because every instance owns an ONNX Runtime session
with its own weights and arena; eight streams once meant eight copies of the
model in memory.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .bus import EventBus
from .config import Settings
from .detect.base import Detector
from .detect.registry import build_detector
from .events.zones import ZoneSet
from .review.reviewer import EventReviewer
from .store.sqlite_store import EventStore
from .telemetry.metrics import Metrics
from .worker import StreamConfig, StreamState, StreamWorker

logger = logging.getLogger(__name__)

DEFAULT_PIPELINE_ID = "default-pipeline"


@dataclass(slots=True)
class PipelineParams:
    """Per-pipeline event thresholds.

    The defaults here are the ones the previous API documented, kept so a
    caller that sends an explicit ``params`` block behaves exactly as before.
    A pipeline created without them takes its values from the service
    configuration via :meth:`from_settings`; previously these four numbers were
    hardcoded at every entry point, so ``CVED_MIN_EVENT_OBJECTS`` and the
    clip-duration settings had no effect on the default pipeline.
    """

    min_clip_duration: float = 5.0
    max_clip_duration: float = 30.0
    frame_skip_interval: int = 0
    minimum_detection_threshold: int = 3
    min_dwell_seconds: float = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> PipelineParams:
        """Pipeline defaults derived from the effective configuration."""
        return cls(
            min_clip_duration=settings.min_clip_seconds,
            max_clip_duration=settings.max_clip_seconds,
            frame_skip_interval=settings.frame_stride,
            minimum_detection_threshold=settings.min_event_objects,
            min_dwell_seconds=settings.min_dwell_seconds,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "min_clip_duration": self.min_clip_duration,
            "max_clip_duration": self.max_clip_duration,
            "frame_skip_interval": self.frame_skip_interval,
            "minimum_detection_threshold": self.minimum_detection_threshold,
            "min_dwell_seconds": self.min_dwell_seconds,
        }


@dataclass(slots=True)
class Pipeline:
    id: str
    name: str
    type: str = "object_detection"
    endpoint_url: str | None = None
    config: str | None = None
    params: PipelineParams = field(default_factory=PipelineParams)
    created_at: str = ""
    status: str = "created"

    def to_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "endpoint_url": self.endpoint_url,
            "config": self.config,
            "params": self.params.to_payload(),
            "created_at": self.created_at,
            "status": self.status,
        }


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PipelineRegistry:
    """In-memory pipeline definitions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._pipelines: dict[str, Pipeline] = {}
        self._lock = threading.RLock()
        self._settings = settings

    @property
    def default_params(self) -> PipelineParams:
        """Params a pipeline gets when the caller specifies none."""
        if self._settings is None:
            return PipelineParams()
        return PipelineParams.from_settings(self._settings)

    def ensure_default(self) -> Pipeline:
        # The get and the create stay in one lock acquisition. Releasing it
        # between them let two concurrent first callers both pass the get;
        # create() then resolved the id collision by generating a random uuid,
        # leaving a second, permanent "Default Pipeline" in the registry.
        # self._lock is an RLock, so the nested acquisition in create() is fine.
        with self._lock:
            existing = self._pipelines.get(DEFAULT_PIPELINE_ID)
            if existing is not None:
                return existing
            return self.create(name="Default Pipeline", pipeline_id=DEFAULT_PIPELINE_ID)

    def create(
        self,
        *,
        name: str,
        pipeline_id: str | None = None,
        type: str = "object_detection",
        endpoint_url: str | None = None,
        config: str | None = None,
        params: PipelineParams | None = None,
    ) -> Pipeline:
        with self._lock:
            identifier = pipeline_id or uuid.uuid4().hex
            while identifier in self._pipelines:
                identifier = uuid.uuid4().hex
            pipeline = Pipeline(
                id=identifier,
                name=name,
                type=type,
                endpoint_url=endpoint_url,
                config=config,
                params=params or self.default_params,
                created_at=_timestamp(),
            )
            self._pipelines[identifier] = pipeline
            return pipeline

    def get(self, pipeline_id: str) -> Pipeline | None:
        with self._lock:
            return self._pipelines.get(pipeline_id)

    def list(self) -> list[Pipeline]:
        with self._lock:
            return sorted(self._pipelines.values(), key=lambda item: item.created_at)

    def delete(self, pipeline_id: str) -> bool:
        with self._lock:
            return self._pipelines.pop(pipeline_id, None) is not None


class StreamManager:
    """Owns stream workers and the detectors they share."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: EventStore | None = None,
        reviewer: EventReviewer | None = None,
        metrics: Metrics | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.reviewer = reviewer
        self.metrics = metrics
        self.bus = bus

        self._workers: dict[str, StreamWorker] = {}
        self._detectors: dict[float, Detector] = {}
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------ set-up
    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def detector_for(self, conf_threshold: float | None = None) -> Detector:
        """Return a shared detector for the given confidence threshold."""
        threshold = round(
            self.settings.conf_threshold if conf_threshold is None else conf_threshold, 4
        )
        with self._lock:
            detector = self._detectors.get(threshold)
            if detector is None:
                detector = build_detector(self.settings, conf_threshold=threshold)
                self._detectors[threshold] = detector
                logger.info(
                    "Detector '%s' ready (conf=%.2f, providers=%s)",
                    getattr(detector, "name", "unknown"),
                    threshold,
                    ", ".join(getattr(detector, "providers", [])),
                )
            return detector

    def warm_up(self) -> dict[str, Any]:
        """Load the default detector eagerly so the first stream is not slow."""
        detector = self.detector_for()
        return {
            "detector": getattr(detector, "name", "unknown"),
            "providers": getattr(detector, "providers", []),
            "input_size": list(getattr(detector, "input_size", ())),
        }

    # ----------------------------------------------------------------- streams
    def add_stream(
        self,
        *,
        stream_url: str,
        pipeline: Pipeline,
        stream_name: str | None = None,
        sensor_id: str | None = None,
        output_dir: Path | None = None,
        prompt: str | None = None,
        conf_threshold: float | None = None,
        rois: Any = None,
        overlay: bool | None = None,
        loop_source: bool = False,
    ) -> StreamWorker:
        """Create and start a worker for ``stream_url``.

        A file source is validated before the worker starts so a typo returns an
        error to the caller instead of a stream that reports ``running`` and
        never produces an event.
        """
        stream_id = uuid.uuid4().hex
        params = pipeline.params

        lowered = stream_url.lower()
        is_live = lowered.startswith(
            ("rtsp://", "rtsps://", "rtmp://", "udp://", "tcp://", "http://", "https://")
        )
        if not is_live:
            candidate = Path(stream_url).expanduser()
            if not candidate.exists():
                raise FileNotFoundError(f"video file not found: {stream_url}")
            if not candidate.is_file():
                raise IsADirectoryError(f"not a video file: {stream_url}")
            stream_url = str(candidate)

        config = StreamConfig(
            stream_id=stream_id,
            stream_url=stream_url,
            pipeline_id=pipeline.id,
            stream_name=stream_name or f"stream-{stream_id[:6]}",
            sensor_id=sensor_id,
            output_dir=output_dir or self.settings.output_dir,
            prompt=prompt,
            conf_threshold=conf_threshold,
            zones=ZoneSet.from_rois(rois),
            overlay=self.settings.overlay if overlay is None else overlay,
            min_event_objects=max(1, params.minimum_detection_threshold),
            min_dwell_seconds=max(0.0, params.min_dwell_seconds),
            frame_stride=max(0, params.frame_skip_interval),
            # A pipeline configured with min > max would discard every event,
            # so the shorter of the two wins as the minimum.
            min_clip_seconds=float(min(params.min_clip_duration, params.max_clip_duration)),
            max_clip_seconds=float(params.max_clip_duration),
            loop_source=loop_source,
        )
        config.output_dir.mkdir(parents=True, exist_ok=True)

        worker = StreamWorker(
            config,
            settings=self.settings,
            detector=self.detector_for(conf_threshold),
            store=self.store,
            reviewer=self.reviewer,
            metrics=self.metrics,
            bus=self.bus,
            loop=self._loop,
        )

        with self._lock:
            self._workers[stream_id] = worker
        worker.start()
        self._update_active_gauge()
        return worker

    def get(self, stream_id: str) -> StreamWorker | None:
        with self._lock:
            return self._workers.get(stream_id)

    def list(self) -> list[StreamWorker]:
        with self._lock:
            return sorted(self._workers.values(), key=lambda item: item.created_at)

    def remove(self, stream_id: str, *, timeout: float = 10.0) -> bool:
        with self._lock:
            worker = self._workers.pop(stream_id, None)
        if worker is None:
            return False
        worker.stop(timeout)
        self._update_active_gauge()
        return True

    def prune_finished(self) -> int:
        """Drop workers whose threads have ended. Returns how many were removed."""
        terminal = {StreamState.COMPLETED, StreamState.STOPPED, StreamState.ERROR}
        with self._lock:
            done = [
                stream_id
                for stream_id, worker in self._workers.items()
                if worker.state in terminal and not worker.is_alive
            ]
            for stream_id in done:
                self._workers.pop(stream_id, None)
        if done:
            self._update_active_gauge()
        return len(done)

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1
                for worker in self._workers.values()
                if worker.state in (StreamState.RUNNING, StreamState.STARTING)
            )

    def shutdown(self, *, timeout: float = 10.0) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
            detectors = list(self._detectors.values())
            self._detectors.clear()

        for worker in workers:
            worker.request_stop()
        for worker in workers:
            worker.stop(timeout)
        for detector in detectors:
            try:
                detector.close()
            except Exception:  # pragma: no cover - best-effort cleanup
                logger.debug("Detector close failed", exc_info=True)
        self._update_active_gauge()

    def _update_active_gauge(self) -> None:
        if self.metrics is not None:
            self.metrics.streams_active.set(self.active_count())
