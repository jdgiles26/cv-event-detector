"""Stream lifecycle and live preview endpoints."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse

from ..schemas import (
    AddStreamRequest,
    AddStreamResponse,
    RemoveStreamRequest,
    RemoveStreamResponse,
)
from ..state import AppState, get_state, require_api_key

logger = logging.getLogger(__name__)

# require_api_key is attached to the whole router, not to individual routes:
# the reads serve footage and configuration, so they need the same guard as
# the writes. /health, /ready and /metrics live on health.router, which has
# no such dependency, so probes keep working without a credential.
router = APIRouter(prefix="/api", tags=["streams"], dependencies=[Depends(require_api_key)])

_MJPEG_BOUNDARY = "cvedframe"
_PREVIEW_INTERVAL = 0.1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@router.post(
    "/addstream",
    response_model=AddStreamResponse,
    status_code=202,
    summary="Submit a stream for processing",
)
async def add_stream(
    request: AddStreamRequest, state: AppState = Depends(get_state)
) -> AddStreamResponse:
    """Start processing a video file or live feed.

    Returns 202: processing is asynchronous. Poll
    ``/api/streams/{stream_id}/status``, watch ``/api/events/stream`` for live
    updates, or query ``/api/events`` for results.
    """
    pipeline = state.pipelines.get(request.pipeline_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail=f"pipeline {request.pipeline_id} not found")

    cv_params = request.cv_params
    output_dir = (
        Path(request.output_folder).expanduser()
        if request.output_folder
        else state.settings.output_dir
    )

    try:
        worker = await asyncio.to_thread(
            state.manager.add_stream,
            stream_url=request.stream_url,
            pipeline=pipeline,
            stream_name=request.stream_name,
            sensor_id=request.sensor_id,
            output_dir=output_dir,
            prompt=cv_params.gdinoprompt if cv_params else None,
            conf_threshold=cv_params.gdinothreshold if cv_params else None,
            rois=cv_params.gdino_rois if cv_params else None,
            overlay=cv_params.overlay if cv_params else None,
            loop_source=request.loop_source,
        )
    except (FileNotFoundError, IsADirectoryError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        # A detector that cannot load is a configuration problem the caller
        # needs to see, not a stream that silently never produces events.
        logger.exception("Failed to start stream for %s", request.stream_url)
        raise HTTPException(status_code=503, detail=f"could not start stream: {exc}") from exc

    return AddStreamResponse(
        stream_id=worker.config.stream_id,
        pipeline_id=pipeline.id,
        status="success",
        processing_state=worker.state.value,
        message="Stream submitted for processing",
        timestamp=_now(),
    )


@router.get("/streams", summary="List streams")
async def list_streams(state: AppState = Depends(get_state)) -> dict[str, Any]:
    workers = state.manager.list()
    return {
        "status": "success",
        "count": len(workers),
        "active": state.manager.active_count(),
        "streams": [worker.snapshot() for worker in workers],
    }


@router.get("/streams/{stream_id}/status", summary="Stream status")
async def stream_status(stream_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    worker = state.manager.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"stream {stream_id} not found")
    snapshot = worker.snapshot()
    return {
        "stream_id": stream_id,
        "status": snapshot["processing_state"],
        "processing_state": snapshot["processing_state"],
        "message": f"Stream is {snapshot['processing_state']}",
        "timestamp": _now(),
        "detail": snapshot,
    }


@router.delete(
    "/stream",
    response_model=RemoveStreamResponse,
    summary="Stop and remove a stream",
)
async def remove_stream(
    request: RemoveStreamRequest, state: AppState = Depends(get_state)
) -> RemoveStreamResponse:
    """Stop a stream and wait for its worker thread to exit."""
    worker = state.manager.get(request.stream_id)
    if worker is None:
        return RemoveStreamResponse(
            stream_id=request.stream_id,
            status="error",
            message=f"Stream {request.stream_id} not found",
            timestamp=_now(),
            error_code=404,
            error_details=f"Stream {request.stream_id} does not exist",
        )

    stopped = await asyncio.to_thread(state.manager.remove, request.stream_id)
    return RemoveStreamResponse(
        stream_id=request.stream_id,
        status="success" if stopped else "error",
        message="Stream removed successfully" if stopped else "Stream did not stop cleanly",
        timestamp=_now(),
        error_code=None if stopped else 500,
        error_details=None if stopped else "worker thread did not exit within the timeout",
    )


@router.post(
    "/streams/prune",
    summary="Forget finished streams",
)
async def prune_streams(state: AppState = Depends(get_state)) -> dict[str, Any]:
    removed = await asyncio.to_thread(state.manager.prune_finished)
    return {"status": "success", "removed": removed}


@router.get(
    "/streams/{stream_id}/snapshot.jpg",
    summary="Latest annotated frame",
    response_class=Response,
)
async def stream_snapshot(stream_id: str, state: AppState = Depends(get_state)) -> Response:
    worker = state.manager.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"stream {stream_id} not found")
    frame = worker.preview_frame()
    if frame is None:
        raise HTTPException(
            status_code=503,
            detail="no frame available yet (the stream may still be opening, "
            "or preview is disabled via CVED_PREVIEW_ENABLED=false)",
        )
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get(
    "/streams/{stream_id}/preview.mjpg",
    summary="Live MJPEG preview",
    response_class=StreamingResponse,
)
async def stream_preview(stream_id: str, state: AppState = Depends(get_state)) -> StreamingResponse:
    """Multipart MJPEG stream of annotated frames.

    Readable by a plain ``<img src=...>``, which keeps the console free of any
    video-player dependency.
    """
    worker = state.manager.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"stream {stream_id} not found")
    if not state.settings.preview_enabled:
        raise HTTPException(status_code=409, detail="preview is disabled")

    async def frames() -> AsyncIterator[bytes]:
        last: bytes | None = None
        idle = 0
        while True:
            if not worker.is_alive and worker.preview_frame() is None:
                return
            frame = worker.preview_frame()
            if frame is not None and frame is not last:
                last = frame
                idle = 0
                yield (
                    b"--" + _MJPEG_BOUNDARY.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"
                )
            else:
                idle += 1
                # Stop after ~30s of no new frames so a finished stream does
                # not hold the connection open indefinitely.
                if idle > int(30 / _PREVIEW_INTERVAL):
                    return
            await asyncio.sleep(_PREVIEW_INTERVAL)

    return StreamingResponse(
        frames(),
        media_type=f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
