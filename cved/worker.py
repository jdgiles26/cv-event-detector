"""Per-stream processing worker.

One :class:`StreamWorker` owns one video source and runs the whole chain:
capture, detection, tracking, event decisioning, clip writing, persistence and
(optionally) local VLM review.

The worker body runs on a dedicated thread because OpenCV's ``VideoCapture`` is
blocking, while review is awaited on the API's asyncio loop via
``run_coroutine_threadsafe``. Two concrete defects in the previous design are
addressed here:

* **A fake process handle.** ``StreamInfo.process`` was a dynamically created
  object whose ``terminate`` was a bare ``Event.set`` and whose ``join``
  indexed into ``*args``, so stopping a stream neither waited for the thread nor
  reported whether it had actually stopped. The worker now exposes a real
  lifecycle with a bounded, observable shutdown.
* **Failure invisibility.** A capture that never opened printed a line and left
  the stream marked ``running`` forever. State, error text and counters are now
  part of the worker's observable snapshot.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import cv2

from .bus import EventBus
from .config import Settings
from .detect.base import Detection, Detector
from .detect.prompts import PromptResolution, resolve_prompt
from .events.clip import ClipArtifacts, write_event
from .events.engine import EngineState, Event, EventEngine, FrameRecord
from .events.zones import ZoneSet
from .overlay import downscale, draw_detections, encode_jpeg
from .review.reviewer import EventReviewer, context_from_event
from .store.sqlite_store import EventStore, ReviewStatus
from .telemetry.metrics import Metrics
from .telemetry.tracing import span
from .track.tracker import IouTracker

logger = logging.getLogger(__name__)

_RTSP_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "udp://", "tcp://", "http://", "https://")
_OPEN_RETRY_DELAYS = (1.0, 2.0, 5.0)
_PREVIEW_QUALITY = 70
_CLIP_QUALITY = 88


class StreamState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass(slots=True)
class StreamConfig:
    """Everything needed to process one stream."""

    stream_id: str
    stream_url: str
    pipeline_id: str
    stream_name: str = "stream"
    sensor_id: str | None = None
    output_dir: Path = field(default_factory=lambda: Path("/tmp/via/output"))
    prompt: str | None = None
    conf_threshold: float | None = None
    zones: ZoneSet = field(default_factory=ZoneSet)
    overlay: bool = True
    min_event_objects: int = 3
    min_dwell_seconds: float = 0.0
    frame_stride: int = 0
    min_clip_seconds: float = 1.0
    max_clip_seconds: float = 30.0
    loop_source: bool = False

    @property
    def is_live(self) -> bool:
        return self.stream_url.lower().startswith(_RTSP_SCHEMES)


class StreamWorker:
    """Processes one video source on a dedicated thread."""

    def __init__(
        self,
        config: StreamConfig,
        *,
        settings: Settings,
        detector: Detector,
        store: EventStore | None = None,
        reviewer: EventReviewer | None = None,
        metrics: Metrics | None = None,
        bus: EventBus | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self.detector = detector
        self.store = store
        self.reviewer = reviewer
        self.metrics = metrics
        self.bus = bus
        self._loop = loop

        self.prompt: PromptResolution = resolve_prompt(config.prompt)
        self.state = StreamState.STARTING
        self.error: str | None = None
        self.created_at = time.time()
        self.started_at: float | None = None
        self.finished_at: float | None = None

        self.frames_read = 0
        self.frames_processed = 0
        self.frames_skipped = 0
        self.detections_total = 0
        self.events_written = 0
        self.last_detection_count = 0
        self.observed_fps = 0.0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._preview: bytes | None = None
        self._preview_lock = threading.Lock()
        self._engine: EventEngine | None = None
        self._tracker = IouTracker(
            iou_threshold=settings.iou_threshold,
            min_hits=2 if config.is_live else 1,
        )
        self._review_tasks: set[asyncio.Future[Any]] = set()

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError(f"worker {self.config.stream_id} already started")
        self._thread = threading.Thread(
            target=self._run,
            name=f"cved-stream-{self.config.stream_name}",
            daemon=True,
        )
        self._thread.start()

    def request_stop(self) -> None:
        self._stop.set()
        if self.state in (StreamState.STARTING, StreamState.RUNNING):
            self.state = StreamState.STOPPING

    def stop(self, timeout: float = 10.0) -> bool:
        """Signal the worker and wait for it. Returns whether it stopped."""
        self.request_stop()
        thread = self._thread
        if thread is None:
            self.state = StreamState.STOPPED
            return True
        thread.join(timeout)
        stopped = not thread.is_alive()
        if stopped and self.state not in (StreamState.ERROR, StreamState.COMPLETED):
            self.state = StreamState.STOPPED
        elif not stopped:
            logger.warning(
                "Worker for %s did not stop within %.1fs", self.config.stream_name, timeout
            )
        return stopped

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the worker finishes on its own. Returns whether it did.

        Used by offline processing (``cved process``), where the point is to run
        a file to completion rather than to stop it early.
        """
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def preview_frame(self) -> bytes | None:
        with self._preview_lock:
            return self._preview

    def snapshot(self) -> dict[str, Any]:
        engine = self._engine
        return {
            "stream_id": self.config.stream_id,
            "pipeline_id": self.config.pipeline_id,
            "stream_name": self.config.stream_name,
            "stream_url": self.config.stream_url,
            "sensor_id": self.config.sensor_id,
            "processing_state": self.state.value,
            "error": self.error,
            "is_live": self.config.is_live,
            "prompt": self.prompt.prompt,
            "trigger_classes": list(self.prompt.class_names),
            "unresolved_prompt_terms": list(self.prompt.unresolved),
            "zones": self.config.zones.to_payload(),
            "min_event_objects": self.config.min_event_objects,
            "frames_read": self.frames_read,
            "frames_processed": self.frames_processed,
            "frames_skipped": self.frames_skipped,
            "detections_total": self.detections_total,
            "last_detection_count": self.last_detection_count,
            "events_written": self.events_written,
            "events_discarded": engine.events_discarded if engine else 0,
            "observed_fps": round(self.observed_fps, 2),
            "buffered_bytes": engine.buffered_bytes if engine else 0,
            "engine_state": engine.state.value if engine else "idle",
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "detector": getattr(self.detector, "name", "unknown"),
            "has_preview": self._preview is not None,
        }

    # ---------------------------------------------------------------- main body
    def _run(self) -> None:
        try:
            capture = self._open_capture()
        except Exception as exc:
            self.state = StreamState.ERROR
            self.error = str(exc)
            self.finished_at = time.time()
            logger.error("Stream %s failed to open: %s", self.config.stream_name, exc)
            self._publish({"type": "stream.error", "stream": self.snapshot()})
            return

        # Everything from here on is guarded. Previously the fps probe, the
        # EventEngine construction and the start notification sat outside the
        # try, so a failure in any of them killed the thread with the state
        # still STARTING -- which active_count() counts as active and
        # prune_finished() never removes -- and leaked the capture handle.
        try:
            source_fps = capture.get(cv2.CAP_PROP_FPS)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            if not source_fps or source_fps <= 0 or source_fps > 240:
                source_fps = 30.0

            self._engine = EventEngine(
                stream_id=self.config.stream_id,
                stream_name=self.config.stream_name,
                fps=source_fps,
                frame_width=width,
                frame_height=height,
                prompt=self.prompt,
                zones=self.config.zones,
                min_event_objects=self.config.min_event_objects,
                min_dwell_seconds=self.config.min_dwell_seconds,
                pre_event_seconds=self.settings.pre_event_seconds,
                post_event_seconds=self.settings.post_event_seconds,
                min_clip_seconds=self.config.min_clip_seconds,
                max_clip_seconds=self.config.max_clip_seconds,
                cooldown_seconds=self.settings.event_cooldown_seconds,
                require_confirmed=self.config.is_live,
            )

            self.state = StreamState.RUNNING
            self.started_at = time.time()
            logger.info(
                "Stream %s running: %dx%d @ %.1ffps, trigger=%d of [%s]",
                self.config.stream_name,
                width,
                height,
                source_fps,
                self.config.min_event_objects,
                ", ".join(self.prompt.class_names[:8]),
            )
            self._publish({"type": "stream.started", "stream": self.snapshot()})

            stride = max(0, self.config.frame_stride)
            since = 0
            wall_start = time.monotonic()
            read_failures = 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    if self.config.loop_source and not self.config.is_live:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        read_failures = 0
                        continue
                    if self.config.is_live and read_failures < 30:
                        # Transient drop on a live feed: back off briefly.
                        read_failures += 1
                        self._count_failure("read")
                        time.sleep(0.2)
                        continue
                    logger.info("Stream %s reached end of source", self.config.stream_name)
                    break

                read_failures = 0
                self.frames_read += 1

                if stride > 0:
                    since += 1
                    if since <= stride:
                        self.frames_skipped += 1
                        if self.metrics:
                            self.metrics.frames_skipped.labels(self.config.stream_name).inc()
                        continue
                    since = 0

                timestamp = self._frame_timestamp(capture)
                try:
                    self._process_frame(frame, timestamp)
                except Exception as exc:
                    self._count_failure("process")
                    logger.exception(
                        "Frame %d on %s failed: %s",
                        self.frames_read,
                        self.config.stream_name,
                        exc,
                    )
                    continue

                elapsed = time.monotonic() - wall_start
                if elapsed > 0:
                    self.observed_fps = self.frames_processed / elapsed
                    if self.metrics:
                        self.metrics.stream_fps.labels(self.config.stream_name).set(
                            self.observed_fps
                        )

            # Close any event still open when the stream ends.
            if self._engine is not None:
                trailing = self._engine.flush(self._tracker.tracks)
                if trailing is not None:
                    self._finish_event(trailing)

        except Exception as exc:
            self.state = StreamState.ERROR
            self.error = str(exc)
            logger.exception("Stream %s failed: %s", self.config.stream_name, exc)
            self._publish({"type": "stream.error", "stream": self.snapshot()})
        finally:
            capture.release()
            self.finished_at = time.time()
            if self.state is StreamState.STOPPING:
                self.state = StreamState.STOPPED
            elif self.state is StreamState.RUNNING:
                self.state = StreamState.COMPLETED
            elif self.state is StreamState.STARTING:
                # Reached only if the guarded block failed before RUNNING.
                self.state = StreamState.ERROR
                self.error = self.error or "stream failed during startup"
            if self.metrics:
                self.metrics.buffer_bytes.labels(self.config.stream_name).set(0)
            logger.info(
                "Stream %s finished: %d frames read, %d processed, %d events",
                self.config.stream_name,
                self.frames_read,
                self.frames_processed,
                self.events_written,
            )
            self._publish({"type": "stream.finished", "stream": self.snapshot()})

    # ------------------------------------------------------------------ helpers
    def _open_capture(self) -> cv2.VideoCapture:
        """Open the source, retrying live feeds that are briefly unavailable."""
        url = self.config.stream_url
        if not self.config.is_live:
            path = Path(url).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"video file not found: {url}")
            url = str(path)

        attempts = len(_OPEN_RETRY_DELAYS) + 1 if self.config.is_live else 1
        last_error = ""
        for attempt in range(attempts):
            capture = cv2.VideoCapture(url)
            if capture.isOpened():
                if self.config.is_live:
                    # Keep latency low on live feeds by not queueing frames.
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                return capture
            capture.release()
            last_error = f"OpenCV could not open {self.config.stream_url!r}"
            if attempt < len(_OPEN_RETRY_DELAYS):
                delay = _OPEN_RETRY_DELAYS[attempt]
                logger.warning(
                    "Opening %s failed (attempt %d/%d); retrying in %.0fs",
                    self.config.stream_name,
                    attempt + 1,
                    attempts,
                    delay,
                )
                if self._stop.wait(delay):
                    break
        raise RuntimeError(last_error or "could not open stream")

    def _frame_timestamp(self, capture: cv2.VideoCapture) -> float:
        """Presentation timestamp in seconds.

        Prefers the container's own clock and falls back to frame index over
        fps. Event timing must never depend on wall-clock time, or a file
        processed faster than real time behaves differently from a live feed.
        """
        position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
        if position_ms and position_ms > 0:
            return float(position_ms) / 1000.0
        engine = self._engine
        fps = engine.fps if engine else 30.0
        return self.frames_read / fps if fps > 0 else float(self.frames_read)

    def _process_frame(self, frame: Any, timestamp: float) -> None:
        engine = self._engine
        assert engine is not None
        pipeline_started = time.perf_counter()

        with span(
            "cved.frame",
            stream=self.config.stream_name,
            frame=self.frames_read,
        ):
            inference_started = time.perf_counter()
            detections: list[Detection] = self.detector.detect(frame)
            inference_seconds = time.perf_counter() - inference_started
            if self.metrics:
                self.metrics.inference_seconds.labels(
                    getattr(self.detector, "name", "unknown")
                ).observe(inference_seconds)

            # Keep only classes the prompt asks for before tracking, so track
            # ids are not consumed by objects nobody asked about.
            detections = [d for d in detections if self.prompt.allows(d.class_id)]
            detections = self._tracker.update(detections, timestamp=timestamp)

            self.frames_processed += 1
            self.detections_total += len(detections)
            self.last_detection_count = len(detections)
            if self.metrics:
                self.metrics.frames_processed.labels(self.config.stream_name).inc()
                for detection in detections:
                    self.metrics.detections.labels(
                        self.config.stream_name, detection.class_name
                    ).inc()

            recording = engine.state is EngineState.ACTIVE
            status = (
                f"{self.config.stream_name} | f{self.frames_read} | "
                f"obj {len(detections)} | ev {self.events_written}"
            )
            annotated = (
                draw_detections(
                    frame,
                    detections,
                    zones=self.config.zones,
                    status=status,
                    recording=recording,
                )
                if self.config.overlay
                else frame
            )

            record = FrameRecord(
                frame_index=self.frames_read,
                timestamp=timestamp,
                jpeg=encode_jpeg(annotated, _CLIP_QUALITY),
                detections=detections,
            )

            if self.settings.preview_enabled:
                preview = downscale(annotated, self.settings.preview_max_width)
                with self._preview_lock:
                    self._preview = encode_jpeg(preview, _PREVIEW_QUALITY)

            closed = engine.observe(record, self._tracker.tracks)

            if self.metrics:
                self.metrics.buffer_bytes.labels(self.config.stream_name).set(engine.buffered_bytes)
                self.metrics.pipeline_seconds.labels(self.config.stream_name).observe(
                    time.perf_counter() - pipeline_started
                )

        if closed is not None:
            self._finish_event(closed)

    def _finish_event(self, event: Event) -> None:
        """Write, persist and schedule review for a closed event."""
        engine = self._engine
        try:
            write_started = time.perf_counter()
            artifacts = write_event(
                event,
                self.config.output_dir,
                keyframe_count=self.settings.review_keyframes,
            )
            if self.metrics:
                self.metrics.clip_write_seconds.observe(time.perf_counter() - write_started)
        except Exception as exc:
            logger.exception("Failed to write clip for event %s", event.event_id)
            self._publish(
                {
                    "type": "event.error",
                    "event_id": event.event_id,
                    "stream_id": self.config.stream_id,
                    "error": str(exc),
                }
            )
            return

        keyframe_paths = self._write_keyframes(artifacts, event.event_id)
        self.events_written += 1
        if self.metrics:
            self.metrics.events_emitted.labels(self.config.stream_name, event.close_reason).inc()
            if engine is not None:
                self.metrics.buffer_bytes.labels(self.config.stream_name).set(engine.buffered_bytes)

        review_pending = bool(
            self.settings.review_enabled and self.reviewer is not None and artifacts.keyframes
        )
        status = ReviewStatus.PENDING if review_pending else ReviewStatus.DISABLED

        if self.store is not None:
            try:
                self.store.insert_event(
                    event,
                    clip_path=artifacts.clip_path,
                    metadata_path=artifacts.metadata_path,
                    keyframe_paths=keyframe_paths,
                    codec=artifacts.codec,
                    size_bytes=artifacts.size_bytes,
                    browser_playable=artifacts.browser_playable,
                    review_status=status,
                )
            except Exception:
                logger.exception("Failed to persist event %s", event.event_id)

        payload = {
            "type": "event.created",
            "event": {
                **event.summary(),
                **artifacts.to_payload(),
                "review": {"status": status.value},
                "clip_url": f"/api/events/{event.event_id}/clip",
                "keyframe_urls": [
                    f"/api/events/{event.event_id}/keyframe/{index}"
                    for index in range(len(keyframe_paths))
                ],
            },
        }
        self._publish(payload)

        if review_pending:
            self._schedule_review(event, artifacts)

    def _write_keyframes(self, artifacts: ClipArtifacts, event_id: str) -> list[Path]:
        """Persist review keyframes beside the clip for the console gallery."""
        paths: list[Path] = []
        stem = artifacts.clip_path.stem
        for index, jpeg in enumerate(artifacts.keyframes):
            path = artifacts.clip_path.parent / f"{stem}_kf{index}.jpg"
            try:
                path.write_bytes(jpeg)
            except OSError as exc:
                logger.warning("Could not write keyframe %s: %s", path.name, exc)
                continue
            paths.append(path)
        return paths

    def _schedule_review(self, event: Event, artifacts: ClipArtifacts) -> None:
        """Hand the event to the reviewer on the API's event loop."""
        loop, reviewer = self._loop, self.reviewer
        if loop is None or reviewer is None or loop.is_closed():
            return

        context = context_from_event(
            event,
            min_objects=self.config.min_event_objects,
            zones=[zone.name for zone in self.config.zones.zones],
        )
        coroutine = self._review_and_store(
            reviewer, event.event_id, list(artifacts.keyframes), context
        )
        try:
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError:
            coroutine.close()
            return
        self._review_tasks.add(future)
        future.add_done_callback(self._review_tasks.discard)

    async def _review_and_store(
        self,
        reviewer: EventReviewer,
        event_id: str,
        keyframes: list[bytes],
        context: dict[str, Any],
    ) -> None:
        started = time.perf_counter()
        outcome = await reviewer.review(keyframes, context)
        duration = time.perf_counter() - started

        if self.metrics:
            self.metrics.reviews.labels(outcome.status.value).inc()
            self.metrics.review_seconds.observe(duration)
            self.metrics.breaker_state.set(1 if reviewer.breaker.state.value == "open" else 0)

        if self.store is not None:
            await asyncio.to_thread(
                self.store.set_review,
                event_id,
                status=outcome.status,
                verdict=outcome.verdict_payload(),
                model=outcome.model,
                latency_ms=outcome.latency_ms,
            )

        if self.bus is not None:
            await self.bus.publish(
                {
                    "type": "event.reviewed",
                    "event_id": event_id,
                    "stream_id": self.config.stream_id,
                    "review": {
                        "status": outcome.status.value,
                        "verdict": outcome.verdict_payload(),
                        "model": outcome.model,
                        "latency_ms": outcome.latency_ms,
                        "attempts": outcome.attempts,
                        "error": outcome.error,
                    },
                }
            )

    def _count_failure(self, reason: str) -> None:
        if self.metrics:
            self.metrics.frames_failed.labels(self.config.stream_name, reason).inc()

    def _publish(self, payload: dict[str, Any]) -> None:
        if self.bus is not None:
            self.bus.publish_threadsafe(payload)
