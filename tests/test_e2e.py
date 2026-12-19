"""End-to-end: a real video through the real pipeline.

Nothing in this module is simulated. A video file is generated containing real
photographic objects, submitted to the running application over HTTP, and the
whole chain executes: OpenCV decode, YOLOX inference through ONNX Runtime, IoU
tracking, event decisioning, H.264 clip encoding, keyframe extraction, SQLite
persistence, Server-Sent Event publication and — where a model server is
configured — second-stage review.

The assertions are about observable outcomes: a clip that plays, a database row
that matches it, and timing that depends on presentation timestamps rather than
how fast the host happens to decode.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import cv2
import httpx
import pytest

from cved.config import Settings
from cved.manager import DEFAULT_PIPELINE_ID
from cved.store.sqlite_store import ReviewStatus
from tests.llmserver import Reply, start_model_server
from tests.test_api import live_server, running_app
from tests.videogen import GeneratedVideo, make_event_video

pytestmark = pytest.mark.slow


async def wait_for(predicate, *, timeout: float = 90.0, interval: float = 0.2):
    """Poll ``predicate`` until it returns something truthy."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        result = predicate()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return result
        await asyncio.sleep(interval)
    return None


async def submit(client: httpx.AsyncClient, video: GeneratedVideo, **cv_params) -> str:
    params = {"gdinoprompt": video.class_name or "dog", "gdinothreshold": 0.3}
    params.update(cv_params)
    response = await client.post(
        "/api/addstream",
        json={
            "stream_url": str(video.path),
            "pipeline_id": DEFAULT_PIPELINE_ID,
            "stream_name": "e2e-camera",
            "cv_params": params,
        },
    )
    assert response.status_code == 202, response.text
    return response.json()["stream_id"]


async def drain(client: httpx.AsyncClient, stream_id: str) -> dict:
    """Wait for the stream to finish and return its final snapshot."""
    snapshot = await wait_for(
        lambda: _finished(client, stream_id),
        timeout=120.0,
    )
    assert snapshot is not None, "the stream never reached a terminal state"
    return snapshot


async def _finished(client: httpx.AsyncClient, stream_id: str) -> dict | None:
    response = await client.get(f"/api/streams/{stream_id}/status")
    if response.status_code != 200:
        return None
    detail = response.json()["detail"]
    return detail if detail["processing_state"] in {"completed", "error", "stopped"} else None


@pytest.fixture
def pipeline_settings(settings: Settings) -> Settings:
    """Event thresholds tuned to the generated fixture video."""
    return settings.model_copy(
        update={
            "min_event_objects": 2,
            "pre_event_seconds": 0.5,
            "post_event_seconds": 0.5,
            "min_clip_seconds": 0.5,
            "max_clip_seconds": 10.0,
            "event_cooldown_seconds": 0.2,
            "conf_threshold": 0.30,
            "review_keyframes": 3,
        }
    )


@pytest.fixture
async def app(pipeline_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    async with running_app(pipeline_settings) as client:
        yield client


class TestFullPipeline:
    async def test_a_real_video_produces_a_playable_clip_and_a_database_row(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo, tmp_path: Path
    ) -> None:
        stream_id = await submit(app, event_video)
        final = await drain(app, stream_id)

        assert final["processing_state"] == "completed", final.get("error")
        assert final["error"] is None
        assert final["frames_processed"] == event_video.frame_count
        assert final["detections_total"] > 0, "real inference found nothing"
        assert final["events_written"] >= 1
        # The pre-roll ring keeps its bounded window; nothing may grow past it.
        preroll_budget = int(0.5 * event_video.fps + 3) * 60_000
        assert 0 < final["buffered_bytes"] <= preroll_budget

        listing = (await app.get("/api/events")).json()
        assert listing["total"] == final["events_written"]

        event = listing["events"][0]
        assert event["stream_name"] == "e2e-camera"
        assert event["stream_id"] == stream_id
        assert event["peak_objects"] >= 2
        assert event["class_counts"].get(event_video.class_name, 0) >= 2
        assert event["video"]["width"] == event_video.width
        assert event["video"]["height"] == event_video.height

        # The clip exists, is served, and decodes back to real frames.
        clip = await app.get(event["clip_url"])
        assert clip.status_code == 200
        assert len(clip.content) > 1000

        # Decode exactly the bytes the API served, not the file on disk.
        served = tmp_path / "served.mp4"
        served.write_bytes(clip.content)
        capture = cv2.VideoCapture(str(served))
        try:
            assert capture.isOpened()
            frames = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                assert frame.shape == (event_video.height, event_video.width, 3)
                frames += 1
        finally:
            capture.release()
        assert frames == event["frame_count"]

    async def test_event_window_brackets_the_real_objects(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        """Pre-roll and post-roll must come from frame timestamps.

        The file decodes far faster than real time here, so any wall-clock
        dependence in the event engine would collapse the clip to nothing.
        """
        stream_id = await submit(app, event_video)
        await drain(app, stream_id)

        events = (await app.get("/api/events")).json()["events"]
        assert events

        first_object_at = event_video.object_frames[0] / event_video.fps
        last_object_at = event_video.object_frames[1] / event_video.fps

        earliest = min(e["started_at"] for e in events)
        latest = max(e["ended_at"] for e in events)

        assert earliest < first_object_at, "pre-roll context is missing"
        assert earliest >= first_object_at - 1.0, "pre-roll is longer than configured"
        assert latest > last_object_at - 1.0
        assert sum(e["duration_seconds"] for e in events) < event_video.duration + 1.0

    async def test_keyframes_are_written_and_served(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        stream_id = await submit(app, event_video)
        await drain(app, stream_id)

        event = (await app.get("/api/events")).json()["events"][0]
        assert len(event["keyframe_urls"]) == 3

        for url in event["keyframe_urls"]:
            response = await app.get(url)
            assert response.status_code == 200
            assert response.content.startswith(b"\xff\xd8")

    async def test_metadata_sidecar_describes_every_frame(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        stream_id = await submit(app, event_video)
        await drain(app, stream_id)

        event = (await app.get("/api/events")).json()["events"][0]
        document = (await app.get(f"/api/events/{event['event_id']}/metadata")).json()

        assert document["stream_name"] == "e2e-camera"
        assert len(document["frames"]) == event["frame_count"]
        assert any(frame["objects"] for frame in document["frames"])

        detected = {obj["type"] for frame in document["frames"] for obj in frame["objects"]}
        assert event_video.class_name in detected

    async def test_a_quiet_video_produces_no_events(
        self, app: httpx.AsyncClient, empty_video: GeneratedVideo
    ) -> None:
        """The false-positive guard, end to end.

        The previous detector reported any high-contrast rectangle with a
        plausible aspect ratio as a ``car``, so a blank video generated alerts.
        """
        stream_id = await submit(app, empty_video, gdinoprompt="person . car . dog")
        final = await drain(app, stream_id)

        assert final["processing_state"] == "completed"
        assert final["frames_processed"] == empty_video.frame_count
        assert final["events_written"] == 0
        assert (await app.get("/api/events")).json()["total"] == 0

    async def test_a_region_of_interest_suppresses_the_event(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        """The objects sit in the lower band, so a top-strip ROI excludes them."""
        stream_id = await submit(app, event_video, gdino_rois=[[0, 0, event_video.width, 60]])
        final = await drain(app, stream_id)

        assert final["detections_total"] > 0, "detection must still run"
        assert final["events_written"] == 0, "zone filtering did not apply"

    async def test_frame_stride_processes_a_subset(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        strided = await app.post(
            "/api/pipeline",
            json={
                "name": "strided",
                "params": {
                    "frame_skip_interval": 1,
                    "minimum_detection_threshold": 2,
                    "min_clip_duration": 1,
                    "max_clip_duration": 10,
                },
            },
        )
        pipeline_id = strided.json()["id"]

        response = await app.post(
            "/api/addstream",
            json={
                "stream_url": str(event_video.path),
                "pipeline_id": pipeline_id,
                "stream_name": "strided",
                "cv_params": {"gdinoprompt": "dog"},
            },
        )
        stream_id = response.json()["stream_id"]
        final = await drain(app, stream_id)

        assert final["frames_read"] == event_video.frame_count
        assert final["frames_skipped"] > 0
        assert final["frames_processed"] < event_video.frame_count

    async def test_metrics_record_the_run(
        self, app: httpx.AsyncClient, event_video: GeneratedVideo
    ) -> None:
        stream_id = await submit(app, event_video)
        await drain(app, stream_id)

        body = (await app.get("/metrics")).text
        assert 'cved_frames_processed_total{stream="e2e-camera"}' in body
        assert "cved_inference_seconds" in body
        assert "cved_events_total{reason=" in body
        assert 'cved_detections_total{class_name="dog",stream="e2e-camera"}' in body

    async def test_stopping_mid_stream_is_clean(
        self, app: httpx.AsyncClient, tmp_path: Path, reference_photo: Path
    ) -> None:
        long_video = make_event_video(
            tmp_path / "long.mp4", frame_count=600, object_frames=(10, 590)
        )
        stream_id = await submit(app, long_video)

        started = await wait_for(lambda: _processing(app, stream_id), timeout=60.0, interval=0.1)
        assert started, "the stream never started processing frames"

        removed = await app.request("DELETE", "/api/stream", json={"stream_id": stream_id})
        assert removed.status_code == 200
        assert removed.json()["status"] == "success"

        health = (await app.get("/health")).json()
        assert health["streams"]["active"] == 0


async def _processing(client: httpx.AsyncClient, stream_id: str) -> bool:
    response = await client.get(f"/api/streams/{stream_id}/status")
    if response.status_code != 200:
        return False
    return response.json()["detail"]["frames_processed"] > 2


class TestEndToEndReview:
    """The full chain with second-stage review against a real model server."""

    async def test_events_are_reviewed_and_the_verdict_is_stored(
        self, pipeline_settings: Settings, event_video: GeneratedVideo
    ) -> None:
        server = start_model_server()
        try:
            configured = pipeline_settings.model_copy(
                update={
                    "review_enabled": True,
                    "llm_base_url": server.base_url,
                    "llm_vision_model": "qwen2.5vl:3b",
                    "review_max_retries": 1,
                }
            )
            async with running_app(configured) as client:
                stream_id = await submit(client, event_video)
                final = await drain(client, stream_id)
                assert final["events_written"] >= 1

                reviewed = await wait_for(
                    lambda: _all_reviewed(client), timeout=60.0, interval=0.25
                )
                assert reviewed, "the reviewer never settled the event"

                event = (await client.get("/api/events")).json()["events"][0]
                assert event["review"]["status"] == ReviewStatus.CONFIRMED.value
                assert event["review"]["verdict"]["severity"] == "medium"
                assert event["review"]["model"] == "qwen2.5vl:3b"
                assert event["review"]["latency_ms"] is not None
                assert event["review"]["reviewed_at"]

                # The reviewer saw the real keyframes, not placeholders.
                body = server.chat_requests[-1]["body"]
                images = [
                    part for part in body["messages"][1]["content"] if part["type"] == "image_url"
                ]
                assert len(images) == 3
                assert all(
                    part["image_url"]["url"].startswith("data:image/jpeg;base64,")
                    for part in images
                )
        finally:
            server.shutdown()

    async def test_an_unreachable_reviewer_does_not_lose_events(
        self, pipeline_settings: Settings, event_video: GeneratedVideo
    ) -> None:
        """Detection must survive a model server that is simply not there."""
        from tests.llmserver import free_port

        configured = pipeline_settings.model_copy(
            update={
                "review_enabled": True,
                "llm_base_url": f"http://127.0.0.1:{free_port()}/v1",
                "review_max_retries": 0,
                "review_timeout_seconds": 2.0,
            }
        )
        async with running_app(configured) as client:
            stream_id = await submit(client, event_video)
            final = await drain(client, stream_id)

            assert final["processing_state"] == "completed"
            assert final["events_written"] >= 1

            listing = (await client.get("/api/events")).json()
            assert listing["total"] == final["events_written"]

            settled = await wait_for(
                lambda: _all_reviewed(client, terminal={"error", "unavailable"}),
                timeout=45.0,
            )
            assert settled, "review state was left pending"

            health = (await client.get("/health")).json()
            assert health["status"] == "healthy", "a dead reviewer must not degrade liveness"

    async def test_a_rejected_event_is_marked_as_a_false_positive(
        self, pipeline_settings: Settings, event_video: GeneratedVideo
    ) -> None:
        server = start_model_server()
        try:
            server.script(
                *[
                    Reply(
                        content=json.dumps(
                            {
                                "event_confirmed": False,
                                "confidence": 0.88,
                                "severity": "none",
                                "false_positive_reason": "A reflection, not an animal.",
                            }
                        )
                    )
                    for _ in range(6)
                ]
            )
            configured = pipeline_settings.model_copy(
                update={"review_enabled": True, "llm_base_url": server.base_url}
            )
            async with running_app(configured) as client:
                stream_id = await submit(client, event_video)
                await drain(client, stream_id)
                assert await wait_for(lambda: _all_reviewed(client), timeout=60.0)

                event = (await client.get("/api/events")).json()["events"][0]
                assert event["review"]["status"] == ReviewStatus.REJECTED.value
                assert (
                    event["review"]["verdict"]["false_positive_reason"]
                    == "A reflection, not an animal."
                )

                filtered = (
                    await client.get("/api/events", params={"review_status": "rejected"})
                ).json()
                assert filtered["total"] >= 1
        finally:
            server.shutdown()


async def _all_reviewed(client: httpx.AsyncClient, terminal: set[str] | None = None) -> bool:
    settled = terminal or {"confirmed", "rejected", "inconclusive"}
    listing = (await client.get("/api/events")).json()
    if not listing["events"]:
        return False
    return all(event["review"]["status"] in settled for event in listing["events"])


@pytest.mark.requires_llm
class TestAgainstARealLocalModel:
    """The whole chain with the model server named by the environment.

    Skipped unless ``CVED_TEST_LLM_BASE_URL`` points at a reachable harness.
    This is the configuration a macOS workstation or an exe.dev VM actually
    runs: real detection, real clips, and a real open-source vision model
    adjudicating them.
    """

    async def test_a_real_model_adjudicates_a_real_event(
        self, pipeline_settings: Settings, event_video: GeneratedVideo
    ) -> None:
        import os

        # The docstring promises a skip; reading the variable directly raised
        # KeyError instead, so the whole suite failed on any machine without a
        # model server -- which is every machine that has not opted in.
        base_url = os.environ.get("CVED_TEST_LLM_BASE_URL")
        if not base_url:
            pytest.skip(
                "set CVED_TEST_LLM_BASE_URL to a running OpenAI-compatible "
                "server (for example http://localhost:11434/v1) to run this test"
            )

        configured = pipeline_settings.model_copy(
            update={
                "review_enabled": True,
                "llm_base_url": base_url,
                "llm_vision_model": os.environ.get("CVED_TEST_LLM_VISION_MODEL", "qwen2.5vl:3b"),
                "review_timeout_seconds": float(os.environ.get("CVED_TEST_LLM_TIMEOUT", "300")),
                "review_max_retries": 2,
            }
        )
        async with running_app(configured) as client:
            system = (await client.get("/api/system")).json()
            if not system["llm"]["reachable"]:
                pytest.skip(f"model server unreachable at {configured.llm_base_url}")

            stream_id = await submit(client, event_video)
            final = await drain(client, stream_id)
            assert final["events_written"] >= 1

            settled = await wait_for(
                lambda: _all_reviewed(
                    client,
                    terminal={"confirmed", "rejected", "inconclusive", "error"},
                ),
                timeout=600.0,
                interval=1.0,
            )
            assert settled, "the reviewer never settled the event"

            event = (await client.get("/api/events")).json()["events"][0]
            review = event["review"]
            assert review["status"] != "error", review["verdict"]
            assert review["model"]
            assert review["latency_ms"] > 0

            verdict = review["verdict"]
            assert isinstance(verdict["event_confirmed"], bool)
            assert 0.0 <= verdict["confidence"] <= 1.0
            assert verdict["severity"] in {"none", "low", "medium", "high", "critical"}
            assert isinstance(verdict["summary"], str)
            assert verdict["attempts"] >= 1


class TestLiveUpdatesEndToEnd:
    """Events reach a Server-Sent Events subscriber as they are produced."""

    async def test_subscriber_receives_the_event_as_it_happens(
        self, pipeline_settings: Settings, event_video: GeneratedVideo
    ) -> None:
        async with (
            live_server(pipeline_settings) as client,
            client.stream("GET", "/api/events/stream") as response,
        ):
            lines = response.aiter_lines()
            assert await anext(lines) == ": connected"

            await submit(client, event_video)

            payloads: list[dict] = []
            deadline = asyncio.get_running_loop().time() + 120
            while asyncio.get_running_loop().time() < deadline:
                line = await asyncio.wait_for(anext(lines), timeout=60)
                if line.startswith("data:"):
                    payloads.append(json.loads(line[5:].strip()))
                    if any(p.get("type") == "event.created" for p in payloads):
                        break

        kinds = [payload.get("type") for payload in payloads]
        assert "stream.started" in kinds
        assert "event.created" in kinds

        created = next(p for p in payloads if p["type"] == "event.created")
        assert created["event"]["stream_name"] == "e2e-camera"
        assert created["event"]["clip_url"].startswith("/api/events/")
        assert created["event"]["peak_objects"] >= 2
