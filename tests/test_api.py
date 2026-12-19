"""HTTP surface, exercised through a real ASGI transport.

Every request here runs the actual application: the real lifespan (which loads
the real ONNX detector), the real SQLite store on a temporary path, the real
event bus and the real route handlers. Nothing is patched and no handler is
replaced.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from pydantic import SecretStr

from cved.api.app import create_app
from cved.config import Settings
from cved.events.engine import Event, FrameRecord
from cved.manager import DEFAULT_PIPELINE_ID
from cved.store.sqlite_store import ReviewStatus
from tests.llmserver import DEFAULT_CONTENT, Reply, start_model_server

pytestmark = pytest.mark.usefixtures("weights_dir")


@asynccontextmanager
async def running_app(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Start the real application and return a client wired to its ASGI app."""
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://cved.test", timeout=30.0
        ) as client:
            client.app = app  # type: ignore[attr-defined]
            yield client


@asynccontextmanager
async def live_server(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Serve the application from a real uvicorn listener on a loopback port.

    ``httpx``'s in-process ASGI transport buffers a response before handing it
    back, so it cannot observe an endpoint that never stops sending. The
    streaming endpoints — Server-Sent Events and the MJPEG preview — are
    therefore tested over a real socket against the real server.
    """
    app = create_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve())
    try:
        for _ in range(500):
            if server.started:
                break
            await asyncio.sleep(0.02)
        else:  # pragma: no cover - startup failure
            raise RuntimeError("uvicorn did not start")

        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30.0) as client:
            client.app = app  # type: ignore[attr-defined]
            yield client
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serving, 15)
        except (TimeoutError, asyncio.TimeoutError):  # pragma: no cover
            server.force_exit = True
            await serving


@pytest.fixture
async def api(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    async with running_app(settings) as client:
        yield client


@pytest.fixture
async def served(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    async with live_server(settings) as client:
        yield client


def state_of(client: httpx.AsyncClient):
    return client.app.state.cved  # type: ignore[attr-defined]


def make_event(event_id: str, *, created_at: str, stream_id: str = "s1") -> Event:
    frames = [FrameRecord(frame_index=i, timestamp=i / 10, jpeg=b"x") for i in range(4)]
    return Event(
        event_id=event_id,
        stream_id=stream_id,
        stream_name="cam-1",
        started_at=0.0,
        ended_at=2.0,
        created_at=created_at,
        frames=frames,
        peak_objects=2,
        trigger_prompt="person",
        trigger_classes=("person",),
        class_counts={"person": 2},
        tracks=[],
        close_reason="post_roll_elapsed",
        fps=10.0,
        frame_width=640,
        frame_height=360,
    )


def seed_event(
    client: httpx.AsyncClient,
    event_id: str,
    *,
    created_at: str = "2026-01-01T00:00:00.000+00:00",
    clip: Path | None = None,
    metadata: Path | None = None,
    keyframes: list[Path] | None = None,
    review_status: ReviewStatus = ReviewStatus.DISABLED,
) -> None:
    state_of(client).store.insert_event(
        make_event(event_id, created_at=created_at),
        clip_path=clip,
        metadata_path=metadata,
        keyframe_paths=keyframes or [],
        codec="h264",
        size_bytes=clip.stat().st_size if clip and clip.is_file() else 0,
        browser_playable=True,
        review_status=review_status,
    )


# ---------------------------------------------------------------------- system
class TestSystemEndpoints:
    async def test_health_reports_a_loaded_detector(self, api: httpx.AsyncClient) -> None:
        response = await api.get("/health")
        assert response.status_code == 200

        body = response.json()
        assert body["status"] == "healthy"
        assert body["detector"]["loaded"] is True
        assert body["detector"]["providers"], "the runtime must name its providers"
        assert body["streams"] == {"total": 0, "active": 0, "states": {}}
        assert body["events"]["events"] == 0
        assert body["review"]["enabled"] is False
        assert body["uptime_seconds"] >= 0

    async def test_ready_is_ready(self, api: httpx.AsyncClient) -> None:
        response = await api.get("/ready")
        assert response.status_code == 200
        assert response.json()["checks"] == {
            "detector_loaded": True,
            "store_writable": True,
        }

    async def test_metrics_are_prometheus_text(self, api: httpx.AsyncClient) -> None:
        response = await api.get("/metrics")
        assert response.status_code == 200
        # prometheus_client's current exposition default is OpenMetrics; both
        # formats are accepted by every scraper, so either is correct here.
        content_type = response.headers["content-type"]
        assert "openmetrics-text" in content_type or "text/plain" in content_type
        assert "cved_" in response.text

    async def test_metrics_can_be_disabled(self, settings: Settings) -> None:
        disabled = settings.model_copy(update={"metrics_enabled": False})
        async with running_app(disabled) as client:
            assert (await client.get("/metrics")).status_code == 404

    async def test_detectors_endpoint_lists_registered_weights(
        self, api: httpx.AsyncClient
    ) -> None:
        body = (await api.get("/api/detectors")).json()
        assert body["configured"] == "yolox-nano"
        assert body["active"]["loaded"] is True
        names = {entry["name"] for entry in body["available"]}
        assert {"yolox-nano", "yolox-tiny", "yolox-s"} <= names

    async def test_system_endpoint_reports_effective_settings(self, api: httpx.AsyncClient) -> None:
        body = (await api.get("/api/system")).json()
        assert body["settings"]["min_event_objects"] == 2
        assert body["settings"]["auth_required"] is False
        assert body["settings"]["review_max_retries"] <= 3
        assert body["runtime"]["python"].startswith("3.")
        assert body["bus"]["subscribers"] == 0

    async def test_openapi_schema_is_served(self, api: httpx.AsyncClient) -> None:
        schema = (await api.get("/openapi.json")).json()
        for path in ("/api/addstream", "/api/events", "/api/pipeline", "/health"):
            assert path in schema["paths"]

    async def test_root_serves_the_operator_console(self, api: httpx.AsyncClient) -> None:
        response = await api.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "CV Event Detector" in response.text

    async def test_console_assets_are_served(self, api: httpx.AsyncClient) -> None:
        for asset in ("/ui/app.js", "/ui/styles.css"):
            response = await api.get(asset)
            assert response.status_code == 200, asset
            assert response.content


# ------------------------------------------------------------------- pipelines
class TestPipelines:
    async def test_default_pipeline_exists(self, api: httpx.AsyncClient) -> None:
        body = (await api.get("/api/pipelines")).json()
        assert [p["id"] for p in body["pipelines"]] == [DEFAULT_PIPELINE_ID]

    async def test_create_and_fetch(self, api: httpx.AsyncClient) -> None:
        created = await api.post(
            "/api/pipeline",
            json={
                "name": "Driveway",
                "params": {
                    "min_clip_duration": 2,
                    "max_clip_duration": 12,
                    "frame_skip_interval": 1,
                    "minimum_detection_threshold": 2,
                },
            },
        )
        assert created.status_code == 200
        payload = created.json()
        assert payload["status"] == "success"
        assert payload["created_at"]

        fetched = await api.get(f"/api/pipelines/{payload['id']}")
        assert fetched.status_code == 200
        pipeline = fetched.json()["pipeline"]
        assert pipeline["name"] == "Driveway"
        assert pipeline["params"]["max_clip_duration"] == 12
        assert fetched.json()["streams"] == []

    async def test_unknown_pipeline_is_404(self, api: httpx.AsyncClient) -> None:
        assert (await api.get("/api/pipelines/nope")).status_code == 404

    async def test_name_is_required(self, api: httpx.AsyncClient) -> None:
        assert (await api.post("/api/pipeline", json={})).status_code == 422

    async def test_out_of_range_params_are_rejected(self, api: httpx.AsyncClient) -> None:
        response = await api.post(
            "/api/pipeline",
            json={"name": "bad", "params": {"minimum_detection_threshold": 0}},
        )
        assert response.status_code == 422

    async def test_delete(self, api: httpx.AsyncClient) -> None:
        pipeline_id = (await api.post("/api/pipeline", json={"name": "temp"})).json()["id"]
        deleted = await api.request("DELETE", "/api/pipeline", json={"pipeline_id": pipeline_id})
        assert deleted.status_code == 200
        assert deleted.json()["stopped_streams"] == []
        assert (await api.get(f"/api/pipelines/{pipeline_id}")).status_code == 404

    async def test_delete_requires_an_id(self, api: httpx.AsyncClient) -> None:
        assert (await api.request("DELETE", "/api/pipeline", json={})).status_code == 422

    async def test_delete_unknown_is_404(self, api: httpx.AsyncClient) -> None:
        response = await api.request("DELETE", "/api/pipeline", json={"pipeline_id": "absent"})
        assert response.status_code == 404


# --------------------------------------------------------------------- streams
class TestStreams:
    async def test_submit_a_real_video(self, api: httpx.AsyncClient, event_video) -> None:
        response = await api.post(
            "/api/addstream",
            json={
                "stream_url": str(event_video.path),
                "pipeline_id": DEFAULT_PIPELINE_ID,
                "stream_name": "driveway",
                "cv_params": {"gdinoprompt": "dog", "gdinothreshold": 0.3},
            },
        )
        assert response.status_code == 202

        body = response.json()
        assert body["status"] == "success"
        assert body["pipeline_id"] == DEFAULT_PIPELINE_ID
        assert body["timestamp"]

        status = await api.get(f"/api/streams/{body['stream_id']}/status")
        assert status.status_code == 200
        detail = status.json()["detail"]
        assert detail["stream_name"] == "driveway"
        assert detail["trigger_classes"] == ["dog"]
        assert detail["is_live"] is False

    async def test_missing_file_is_404_not_a_phantom_stream(
        self, api: httpx.AsyncClient, tmp_path: Path
    ) -> None:
        """A typo used to return 202 and then fail silently on the worker thread."""
        response = await api.post(
            "/api/addstream",
            json={
                "stream_url": str(tmp_path / "nope.mp4"),
                "pipeline_id": DEFAULT_PIPELINE_ID,
            },
        )
        assert response.status_code == 404
        assert (await api.get("/api/streams")).json()["count"] == 0

    async def test_directory_as_source_is_404(self, api: httpx.AsyncClient, tmp_path: Path) -> None:
        response = await api.post(
            "/api/addstream",
            json={"stream_url": str(tmp_path), "pipeline_id": DEFAULT_PIPELINE_ID},
        )
        assert response.status_code == 404

    async def test_unknown_pipeline_is_404(self, api: httpx.AsyncClient, event_video) -> None:
        response = await api.post(
            "/api/addstream",
            json={"stream_url": str(event_video.path), "pipeline_id": "absent"},
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("bad", [{}, {"stream_url": "   "}, {"stream_url": "x"}])
    async def test_malformed_submissions_are_422(self, api: httpx.AsyncClient, bad: dict) -> None:
        assert (await api.post("/api/addstream", json=bad)).status_code == 422

    async def test_roi_and_overlay_parameters_are_applied(
        self, api: httpx.AsyncClient, event_video
    ) -> None:
        """cv_params.gdino_rois was previously accepted and then ignored."""
        response = await api.post(
            "/api/addstream",
            json={
                "stream_url": str(event_video.path),
                "pipeline_id": DEFAULT_PIPELINE_ID,
                "cv_params": {
                    "gdinoprompt": "dog",
                    "gdino_rois": [[0, 0, 400, 480]],
                    "overlay": False,
                },
            },
        )
        stream_id = response.json()["stream_id"]
        detail = (await api.get(f"/api/streams/{stream_id}/status")).json()["detail"]
        assert detail["zones"] == [
            {
                "name": "zone_1",
                "points": [[0, 0], [400, 0], [400, 480], [0, 480]],
                "normalised": False,
            }
        ]

    async def test_status_of_unknown_stream_is_404(self, api: httpx.AsyncClient) -> None:
        assert (await api.get("/api/streams/absent/status")).status_code == 404

    async def test_remove_stream(self, api: httpx.AsyncClient, event_video) -> None:
        stream_id = (
            await api.post(
                "/api/addstream",
                json={
                    "stream_url": str(event_video.path),
                    "pipeline_id": DEFAULT_PIPELINE_ID,
                },
            )
        ).json()["stream_id"]

        removed = await api.request("DELETE", "/api/stream", json={"stream_id": stream_id})
        assert removed.status_code == 200
        assert removed.json()["status"] == "success"
        assert (await api.get(f"/api/streams/{stream_id}/status")).status_code == 404

    async def test_remove_unknown_stream_reports_in_body(self, api: httpx.AsyncClient) -> None:
        """The original contract reports this in the body, not as an HTTP error."""
        response = await api.request("DELETE", "/api/stream", json={"stream_id": "absent"})
        assert response.status_code == 200
        assert response.json()["status"] == "error"
        assert response.json()["error_code"] == 404

    async def test_prune_forgets_finished_streams(
        self, api: httpx.AsyncClient, empty_video
    ) -> None:
        await api.post(
            "/api/addstream",
            json={"stream_url": str(empty_video.path), "pipeline_id": DEFAULT_PIPELINE_ID},
        )
        for _ in range(100):
            if (await api.get("/api/streams")).json()["active"] == 0:
                break
            await asyncio.sleep(0.1)

        pruned = await api.post("/api/streams/prune")
        assert pruned.json()["removed"] == 1
        assert (await api.get("/api/streams")).json()["count"] == 0

    async def test_snapshot_of_unknown_stream_is_404(self, api: httpx.AsyncClient) -> None:
        assert (await api.get("/api/streams/absent/snapshot.jpg")).status_code == 404

    async def test_snapshot_returns_a_jpeg(self, api: httpx.AsyncClient, event_video) -> None:
        stream_id = (
            await api.post(
                "/api/addstream",
                json={
                    "stream_url": str(event_video.path),
                    "pipeline_id": DEFAULT_PIPELINE_ID,
                },
            )
        ).json()["stream_id"]

        for _ in range(150):
            response = await api.get(f"/api/streams/{stream_id}/snapshot.jpg")
            if response.status_code == 200:
                assert response.headers["content-type"] == "image/jpeg"
                assert response.content.startswith(b"\xff\xd8"), "must be a real JPEG"
                return
            await asyncio.sleep(0.1)
        pytest.fail("no preview frame was produced")

    async def test_preview_is_multipart_mjpeg(self, served: httpx.AsyncClient, event_video) -> None:
        stream_id = (
            await served.post(
                "/api/addstream",
                json={
                    "stream_url": str(event_video.path),
                    "pipeline_id": DEFAULT_PIPELINE_ID,
                },
            )
        ).json()["stream_id"]

        async with served.stream("GET", f"/api/streams/{stream_id}/preview.mjpg") as response:
            assert response.status_code == 200
            assert "multipart/x-mixed-replace" in response.headers["content-type"]
            async for chunk in response.aiter_bytes():
                if b"Content-Type: image/jpeg" in chunk:
                    return
        pytest.fail("no MJPEG part was delivered")

    async def test_preview_can_be_disabled(self, settings: Settings, event_video) -> None:
        no_preview = settings.model_copy(update={"preview_enabled": False})
        async with running_app(no_preview) as client:
            stream_id = (
                await client.post(
                    "/api/addstream",
                    json={
                        "stream_url": str(event_video.path),
                        "pipeline_id": DEFAULT_PIPELINE_ID,
                    },
                )
            ).json()["stream_id"]
            response = await client.get(f"/api/streams/{stream_id}/preview.mjpg")
            assert response.status_code == 409


# ---------------------------------------------------------------------- events
class TestEventQueries:
    async def test_empty_store(self, api: httpx.AsyncClient) -> None:
        body = (await api.get("/api/events")).json()
        assert body == {"status": "success", "total": 0, "limit": 50, "offset": 0, "events": []}

    async def test_list_and_filter(self, api: httpx.AsyncClient) -> None:
        seed_event(api, "e1", created_at="2026-01-01T00:00:00.000+00:00")
        seed_event(api, "e2", created_at="2026-01-02T00:00:00.000+00:00")

        body = (await api.get("/api/events")).json()
        assert body["total"] == 2
        assert [e["event_id"] for e in body["events"]] == ["e2", "e1"]

        filtered = (await api.get("/api/events", params={"class_name": "person"})).json()
        assert filtered["total"] == 2

        none = (await api.get("/api/events", params={"class_name": "giraffe"})).json()
        assert none["total"] == 0

    async def test_pagination(self, api: httpx.AsyncClient) -> None:
        for index in range(5):
            seed_event(api, f"e{index}", created_at=f"2026-01-0{index + 1}T00:00:00.000+00:00")

        page = (await api.get("/api/events", params={"limit": 2, "offset": 1})).json()
        assert page["total"] == 5
        assert len(page["events"]) == 2
        assert page["offset"] == 1

    @pytest.mark.parametrize(
        "params",
        [{"limit": 0}, {"limit": 501}, {"offset": -1}, {"order": "sideways"}, {"min_objects": 0}],
    )
    async def test_invalid_query_parameters_are_422(
        self, api: httpx.AsyncClient, params: dict
    ) -> None:
        assert (await api.get("/api/events", params=params)).status_code == 422

    async def test_statistics(self, api: httpx.AsyncClient) -> None:
        seed_event(api, "e1", created_at="2026-01-01T00:00:00.000+00:00")
        stats = (await api.get("/api/events/statistics")).json()["statistics"]
        assert stats["events"] == 1
        assert stats["by_stream"] == {"cam-1": 1}

    async def test_get_one_event(self, api: httpx.AsyncClient, tmp_path: Path) -> None:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"video")
        seed_event(api, "e1", clip=clip)

        body = (await api.get("/api/events/e1")).json()
        assert body["event"]["event_id"] == "e1"
        assert body["event"]["clip_url"] == "/api/events/e1/clip"
        assert body["event"]["video"]["browser_playable"] is True

    async def test_event_without_a_clip_reports_no_clip_url(self, api: httpx.AsyncClient) -> None:
        seed_event(api, "e1")
        body = (await api.get("/api/events/e1")).json()
        assert body["event"]["clip_url"] is None

    async def test_unknown_event_is_404(self, api: httpx.AsyncClient) -> None:
        assert (await api.get("/api/events/absent")).status_code == 404

    async def test_stream_path_is_not_treated_as_an_event_id(
        self, served: httpx.AsyncClient
    ) -> None:
        """``/api/events/stream`` must reach the SSE route, not the id route."""
        async with served.stream("GET", "/api/events/stream") as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            assert await anext(response.aiter_lines()) == ": connected"


class TestEventArtifacts:
    async def test_clip_is_served(self, api: httpx.AsyncClient, tmp_path: Path) -> None:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42video-bytes")
        seed_event(api, "e1", clip=clip)

        response = await api.get("/api/events/e1/clip")
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
        assert response.content == clip.read_bytes()

    async def test_missing_clip_file_is_410_not_404(
        self, api: httpx.AsyncClient, tmp_path: Path
    ) -> None:
        """The record exists but the file was swept; that is a different fault."""
        seed_event(api, "e1", clip=tmp_path / "gone.mp4")
        assert (await api.get("/api/events/e1/clip")).status_code == 410

    async def test_event_without_a_clip_is_404(self, api: httpx.AsyncClient) -> None:
        seed_event(api, "e1")
        assert (await api.get("/api/events/e1/clip")).status_code == 404

    async def test_metadata_is_served_as_json(self, api: httpx.AsyncClient, tmp_path: Path) -> None:
        metadata = tmp_path / "clip.json"
        metadata.write_text(json.dumps({"clip_name": "clip", "frames": []}))
        seed_event(api, "e1", metadata=metadata)

        response = await api.get("/api/events/e1/metadata")
        assert response.status_code == 200
        assert response.json()["clip_name"] == "clip"

    async def test_keyframes_are_served_by_index(
        self, api: httpx.AsyncClient, tmp_path: Path
    ) -> None:
        frames = []
        for index in range(2):
            path = tmp_path / f"kf{index}.jpg"
            path.write_bytes(b"\xff\xd8\xff\xe0keyframe\xff\xd9")
            frames.append(path)
        seed_event(api, "e1", keyframes=frames)

        first = await api.get("/api/events/e1/keyframe/0")
        assert first.status_code == 200
        assert first.headers["content-type"] == "image/jpeg"

        assert (await api.get("/api/events/e1/keyframe/2")).status_code == 404
        assert (await api.get("/api/events/e1/keyframe/-1")).status_code == 404

    async def test_delete_removes_record_and_files(
        self, api: httpx.AsyncClient, tmp_path: Path
    ) -> None:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"video")
        keyframe = tmp_path / "kf0.jpg"
        keyframe.write_bytes(b"jpeg")
        seed_event(api, "e1", clip=clip, keyframes=[keyframe])

        response = await api.request("DELETE", "/api/events/e1")
        assert response.status_code == 200
        assert set(response.json()["files_removed"]) == {"clip.mp4", "kf0.jpg"}
        assert not clip.exists()
        assert (await api.get("/api/events/e1")).status_code == 404

    async def test_delete_can_keep_the_files(self, api: httpx.AsyncClient, tmp_path: Path) -> None:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"video")
        seed_event(api, "e1", clip=clip)

        await api.request("DELETE", "/api/events/e1", params={"purge_files": "false"})
        assert clip.exists()


class TestEventReviewEndpoint:
    async def test_review_is_409_when_disabled(self, api: httpx.AsyncClient) -> None:
        seed_event(api, "e1")
        response = await api.post("/api/events/e1/review")
        assert response.status_code == 409
        assert "CVED_REVIEW_ENABLED" in response.json()["detail"]

    async def test_review_runs_against_the_local_model(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        server = start_model_server()
        try:
            enabled = settings.model_copy(
                update={
                    "review_enabled": True,
                    "llm_base_url": server.base_url,
                    "llm_vision_model": "qwen2.5vl:3b",
                }
            )
            async with running_app(enabled) as client:
                keyframe = tmp_path / "kf0.jpg"
                keyframe.write_bytes(b"\xff\xd8\xff\xe0keyframe\xff\xd9")
                seed_event(client, "e1", keyframes=[keyframe], review_status=ReviewStatus.PENDING)

                response = await client.post("/api/events/e1/review")
                assert response.status_code == 200

                body = response.json()
                assert body["status"] == ReviewStatus.CONFIRMED.value
                assert body["verdict"]["severity"] == "medium"
                assert body["attempts"] == 1

                stored = (await client.get("/api/events/e1")).json()["event"]
                assert stored["review"]["status"] == ReviewStatus.CONFIRMED.value
        finally:
            server.shutdown()

    async def test_settled_review_is_not_repeated_without_force(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        server = start_model_server()
        try:
            enabled = settings.model_copy(
                update={"review_enabled": True, "llm_base_url": server.base_url}
            )
            async with running_app(enabled) as client:
                keyframe = tmp_path / "kf0.jpg"
                keyframe.write_bytes(b"\xff\xd8\xff\xe0kf\xff\xd9")
                seed_event(client, "e1", keyframes=[keyframe], review_status=ReviewStatus.PENDING)

                await client.post("/api/events/e1/review")
                calls = len(server.chat_requests)

                again = await client.post("/api/events/e1/review")
                assert again.status_code == 200
                assert len(server.chat_requests) == calls, "cached verdict must be reused"

                server.script(Reply(content=DEFAULT_CONTENT))
                forced = await client.post("/api/events/e1/review", json={"force": True})
                assert forced.status_code == 200
                assert len(server.chat_requests) == calls + 1
        finally:
            server.shutdown()

    async def test_review_without_keyframes_on_disk_is_409(self, settings: Settings) -> None:
        server = start_model_server()
        try:
            enabled = settings.model_copy(
                update={"review_enabled": True, "llm_base_url": server.base_url}
            )
            async with running_app(enabled) as client:
                seed_event(client, "e1", review_status=ReviewStatus.PENDING)
                response = await client.post("/api/events/e1/review")
                assert response.status_code == 409
        finally:
            server.shutdown()

    async def test_review_failure_is_recorded_not_raised(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        server = start_model_server()
        try:
            server.script(*[Reply(status=401) for _ in range(5)])
            enabled = settings.model_copy(
                update={"review_enabled": True, "llm_base_url": server.base_url}
            )
            async with running_app(enabled) as client:
                keyframe = tmp_path / "kf0.jpg"
                keyframe.write_bytes(b"\xff\xd8\xff\xe0kf\xff\xd9")
                seed_event(client, "e1", keyframes=[keyframe], review_status=ReviewStatus.PENDING)

                response = await client.post("/api/events/e1/review")
                assert response.status_code == 200
                assert response.json()["status"] == ReviewStatus.ERROR.value
                assert response.json()["error"]
        finally:
            server.shutdown()


# ------------------------------------------------------------------------ SSE
class TestLiveFeed:
    async def test_published_updates_reach_subscribers(self, served: httpx.AsyncClient) -> None:
        state = state_of(served)

        async with served.stream("GET", "/api/events/stream") as response:
            assert response.status_code == 200
            lines = response.aiter_lines()

            # The handshake comment arrives before anything is published.
            assert await anext(lines) == ": connected"

            await state.bus.publish({"type": "event.created", "event_id": "e1"})

            seen: list[str] = []
            for _ in range(6):
                seen.append(await anext(lines))
                if any(line.startswith("data:") for line in seen):
                    break

        assert "event: event.created" in seen
        payload = json.loads(next(line for line in seen if line.startswith("data:"))[5:].strip())
        assert payload["event_id"] == "e1"

    async def test_subscriber_count_is_reported(self, served: httpx.AsyncClient) -> None:
        async with served.stream("GET", "/api/events/stream") as response:
            lines = response.aiter_lines()
            await anext(lines)
            assert (await served.get("/api/system")).json()["bus"]["subscribers"] == 1

        for _ in range(60):
            if (await served.get("/api/system")).json()["bus"]["subscribers"] == 0:
                return
            await asyncio.sleep(0.1)
        pytest.fail("subscriber was not released on disconnect")


# ----------------------------------------------------------------------- auth
class TestApiKeyEnforcement:
    @pytest.fixture
    async def secured(self, settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
        secret = settings.model_copy(update={"api_key": SecretStr("s3cret")})
        async with running_app(secret) as client:
            yield client

    async def test_liveness_probes_stay_open(self, secured: httpx.AsyncClient) -> None:
        """Only the probes an orchestrator needs before it has any credential."""
        assert (await secured.get("/health")).status_code == 200
        assert (await secured.get("/ready")).status_code in (200, 503)

    async def test_reads_need_a_key_too(self, secured: httpx.AsyncClient) -> None:
        """Reads used to be open; they carried clips, keyframes and the feed.

        Enumerating events discloses what a camera saw, and the clip and
        keyframe endpoints hand over the footage itself, so a read is not less
        sensitive than a mutation here.
        """
        for path in ("/api/events", "/api/pipelines", "/api/system"):
            assert (await secured.get(path)).status_code == 401, path
        assert (
            await secured.get("/api/events", headers={"X-API-Key": "s3cret"})
        ).status_code == 200

    async def test_mutation_without_a_key_is_401(self, secured: httpx.AsyncClient) -> None:
        response = await secured.post("/api/pipeline", json={"name": "x"})
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    async def test_api_key_header_is_accepted(self, secured: httpx.AsyncClient) -> None:
        response = await secured.post(
            "/api/pipeline", json={"name": "x"}, headers={"X-API-Key": "s3cret"}
        )
        assert response.status_code == 200

    async def test_bearer_token_is_accepted(self, secured: httpx.AsyncClient) -> None:
        response = await secured.post(
            "/api/pipeline",
            json={"name": "x"},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert response.status_code == 200

    async def test_wrong_key_is_401(self, secured: httpx.AsyncClient) -> None:
        response = await secured.post(
            "/api/pipeline", json={"name": "x"}, headers={"X-API-Key": "wrong"}
        )
        assert response.status_code == 401

    async def test_every_mutating_route_is_guarded(self, secured: httpx.AsyncClient) -> None:
        calls = [
            ("POST", "/api/addstream", {"stream_url": "x.mp4", "pipeline_id": "p"}),
            ("DELETE", "/api/stream", {"stream_id": "s"}),
            ("POST", "/api/streams/prune", None),
            ("DELETE", "/api/pipeline", {"pipeline_id": "p"}),
            ("POST", "/api/events/e1/review", None),
            ("DELETE", "/api/events/e1", None),
        ]
        for method, path, body in calls:
            response = await secured.request(method, path, json=body)
            assert response.status_code == 401, f"{method} {path} is unguarded"
