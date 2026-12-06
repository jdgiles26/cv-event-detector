"""Prometheus metrics.

The previous implementation reported progress with ``print`` every thirty
frames, which cannot answer "is inference keeping up with the stream" or "how
often does the reviewer reject an event". These metrics are exposed at
``/metrics`` in the standard text format, so Prometheus, Grafana Agent or a
plain ``curl`` can read them.

A dedicated registry is used instead of the process-global default so that
repeated application construction (every test case, for instance) cannot raise
duplicate-collector errors.
"""

from __future__ import annotations

import threading
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.openmetrics.exposition import CONTENT_TYPE_LATEST

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_REVIEW_BUCKETS = (0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 45.0, 90.0, 180.0)


class Metrics:
    """All instrumentation for one process, on one registry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.frames_processed = Counter(
            "cved_frames_processed_total",
            "Frames pulled from a stream and processed.",
            ["stream"],
            registry=self.registry,
        )
        self.frames_skipped = Counter(
            "cved_frames_skipped_total",
            "Frames skipped by the frame-stride setting.",
            ["stream"],
            registry=self.registry,
        )
        self.frames_failed = Counter(
            "cved_frame_failures_total",
            "Frames that could not be read or processed.",
            ["stream", "reason"],
            registry=self.registry,
        )
        self.detections = Counter(
            "cved_detections_total",
            "Detections emitted, by class.",
            ["stream", "class_name"],
            registry=self.registry,
        )
        self.inference_seconds = Histogram(
            "cved_inference_seconds",
            "Wall time for one detector forward pass.",
            ["detector"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.pipeline_seconds = Histogram(
            "cved_frame_pipeline_seconds",
            "Wall time to fully process one frame.",
            ["stream"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.events_emitted = Counter(
            "cved_events_total",
            "Events closed and written, by close reason.",
            ["stream", "reason"],
            registry=self.registry,
        )
        self.events_discarded = Counter(
            "cved_events_discarded_total",
            "Candidate events dropped before writing.",
            ["stream"],
            registry=self.registry,
        )
        self.clip_write_seconds = Histogram(
            "cved_clip_write_seconds",
            "Wall time to encode and write an event clip.",
            buckets=_REVIEW_BUCKETS,
            registry=self.registry,
        )
        self.reviews = Counter(
            "cved_reviews_total",
            "Review outcomes by status.",
            ["status"],
            registry=self.registry,
        )
        self.review_seconds = Histogram(
            "cved_review_seconds",
            "Wall time for one event review, including retries.",
            buckets=_REVIEW_BUCKETS,
            registry=self.registry,
        )
        self.streams_active = Gauge(
            "cved_streams_active",
            "Streams currently being processed.",
            registry=self.registry,
        )
        self.stream_fps = Gauge(
            "cved_stream_fps",
            "Observed processing rate in frames per second.",
            ["stream"],
            registry=self.registry,
        )
        self.buffer_bytes = Gauge(
            "cved_event_buffer_bytes",
            "Bytes held in a stream's pre-roll and active event buffers.",
            ["stream"],
            registry=self.registry,
        )
        self.breaker_state = Gauge(
            "cved_review_breaker_open",
            "1 when the reviewer circuit breaker is open.",
            registry=self.registry,
        )
        self.build_info = Gauge(
            "cved_build_info",
            "Build and runtime metadata (always 1).",
            ["version", "detector", "providers"],
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        """Serialise the registry for the ``/metrics`` endpoint."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    def describe(self) -> dict[str, Any]:
        return {"registry": "dedicated", "content_type": CONTENT_TYPE_LATEST}


_lock = threading.Lock()
_metrics: Metrics | None = None


def get_metrics() -> Metrics:
    """Process-wide metrics singleton."""
    global _metrics
    with _lock:
        if _metrics is None:
            _metrics = Metrics()
        return _metrics


def reset_metrics() -> Metrics:
    """Replace the singleton with a fresh registry. Used by tests."""
    global _metrics
    with _lock:
        _metrics = Metrics()
        return _metrics
