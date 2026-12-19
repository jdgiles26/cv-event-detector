"""Event query, artifact serving, on-demand review and the live SSE feed."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

from ...review.reviewer import ReviewOutcome
from ...store.sqlite_store import EventRecord, ReviewStatus
from ..schemas import EventListResponse, ReviewRequest, ReviewResponse
from ..state import AppState, get_state, require_api_key

logger = logging.getLogger(__name__)

# require_api_key is attached to the whole router, not to individual routes:
# the reads serve footage and configuration, so they need the same guard as
# the writes. /health, /ready and /metrics live on health.router, which has
# no such dependency, so probes keep working without a credential.
router = APIRouter(prefix="/api/events", tags=["events"], dependencies=[Depends(require_api_key)])

_SSE_HEARTBEAT_SECONDS = 15.0


# NOTE: the SSE route is declared before "/{event_id}" so that "stream" is not
# captured as an event id by the dynamic path.
@router.get("/stream", summary="Live event feed (Server-Sent Events)")
async def event_stream(request: Request, state: AppState = Depends(get_state)) -> StreamingResponse:
    """Server-Sent Events carrying event and stream updates as they happen.

    Replaces the console's five-second polling loop. A comment heartbeat keeps
    intermediate proxies from closing an idle connection.
    """

    async def publisher() -> AsyncIterator[bytes]:
        async with state.bus.subscribe() as queue:
            yield b": connected\n\n"
            while True:
                if await request.is_disconnected():
                    return
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=_SSE_HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    yield b": heartbeat\n\n"
                    continue
                except asyncio.CancelledError:
                    return

                event_type = str(payload.get("type", "message"))
                body = json.dumps(payload, default=str)
                yield f"event: {event_type}\ndata: {body}\n\n".encode()

    return StreamingResponse(
        publisher(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("", response_model=EventListResponse, summary="Query stored events")
async def list_events(
    state: AppState = Depends(get_state),
    stream_id: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    class_name: str | None = Query(default=None),
    since: str | None = Query(default=None, description="ISO-8601 lower bound."),
    until: str | None = Query(default=None, description="ISO-8601 upper bound."),
    min_objects: int | None = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    order: str = Query(default="desc", pattern="^(asc|desc)$"),
) -> EventListResponse:
    records, total = await asyncio.to_thread(
        state.store.query,
        stream_id=stream_id,
        review_status=review_status,
        class_name=class_name,
        since=since,
        until=until,
        min_objects=min_objects,
        limit=limit,
        offset=offset,
        order=order,
    )
    return EventListResponse(
        total=total,
        limit=limit,
        offset=offset,
        events=[record.to_payload() for record in records],
    )


@router.get("/statistics", summary="Aggregate event statistics")
async def statistics(state: AppState = Depends(get_state)) -> dict[str, Any]:
    data = await asyncio.to_thread(state.store.statistics)
    return {"status": "success", "statistics": data}


@router.get("/{event_id}", summary="Get one event")
async def get_event(event_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    record = await _require_event(state, event_id)
    return {"status": "success", "event": record.to_payload()}


@router.get("/{event_id}/clip", summary="Download the event clip")
async def get_clip(event_id: str, state: AppState = Depends(get_state)) -> FileResponse:
    record = await _require_event(state, event_id)
    path = _existing_file(record.clip_path, "clip")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=path.name,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/{event_id}/metadata", summary="Full per-frame metadata")
async def get_metadata(event_id: str, state: AppState = Depends(get_state)) -> Response:
    record = await _require_event(state, event_id)
    path = _existing_file(record.metadata_path, "metadata")
    return Response(
        content=path.read_bytes(),
        media_type="application/json",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/{event_id}/keyframe/{index}", summary="One review keyframe")
async def get_keyframe(event_id: str, index: int, state: AppState = Depends(get_state)) -> Response:
    record = await _require_event(state, event_id)
    if index < 0 or index >= len(record.keyframe_paths):
        raise HTTPException(
            status_code=404,
            detail=f"event {event_id} has {len(record.keyframe_paths)} keyframes",
        )
    path = _existing_file(record.keyframe_paths[index], "keyframe")
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.post(
    "/{event_id}/review",
    response_model=ReviewResponse,
    summary="Review or re-review an event with the local model",
)
async def review_event(
    event_id: str,
    request: ReviewRequest | None = None,
    state: AppState = Depends(get_state),
) -> ReviewResponse:
    """Run the local vision model against a stored event's keyframes."""
    record = await _require_event(state, event_id)
    options = request or ReviewRequest()

    if state.reviewer is None:
        raise HTTPException(
            status_code=409,
            detail="review is disabled; set CVED_REVIEW_ENABLED=true and point "
            "CVED_LLM_BASE_URL at a local OpenAI-compatible server",
        )

    settled = {
        ReviewStatus.CONFIRMED.value,
        ReviewStatus.REJECTED.value,
        ReviewStatus.INCONCLUSIVE.value,
    }
    if record.review_status in settled and not options.force:
        return ReviewResponse(
            event_id=event_id,
            status=record.review_status,
            verdict=record.review_verdict,
            model=record.review_model,
            latency_ms=record.review_latency_ms,
        )

    keyframes = [Path(path).read_bytes() for path in record.keyframe_paths if Path(path).is_file()]
    if not keyframes:
        raise HTTPException(status_code=409, detail=f"event {event_id} has no keyframes on disk")

    outcome: ReviewOutcome = await state.reviewer.review(
        keyframes,
        {
            "stream_name": record.stream_name,
            "duration_seconds": record.duration_seconds,
            "peak_objects": record.peak_objects,
            "class_counts": record.class_counts,
            "trigger_classes": record.trigger_prompt,
            "frame_count": len(keyframes),
            "min_objects": 1,
        },
    )

    await asyncio.to_thread(
        state.store.set_review,
        event_id,
        status=outcome.status,
        verdict=outcome.verdict_payload(),
        model=outcome.model,
        latency_ms=outcome.latency_ms,
    )
    state.metrics.reviews.labels(outcome.status.value).inc()
    await state.bus.publish(
        {
            "type": "event.reviewed",
            "event_id": event_id,
            "review": {
                "status": outcome.status.value,
                "verdict": outcome.verdict_payload(),
                "model": outcome.model,
            },
        }
    )

    return ReviewResponse(
        event_id=event_id,
        status=outcome.status.value,
        verdict=outcome.verdict_payload(),
        model=outcome.model,
        latency_ms=outcome.latency_ms,
        attempts=outcome.attempts,
        error=outcome.error,
    )


@router.delete(
    "/{event_id}",
    summary="Delete an event and its files",
)
async def delete_event(
    event_id: str,
    purge_files: bool = Query(default=True),
    state: AppState = Depends(get_state),
) -> dict[str, Any]:
    record = await _require_event(state, event_id)

    removed: list[str] = []
    if purge_files:
        candidates = [record.clip_path, record.metadata_path, *record.keyframe_paths]
        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate)
            with contextlib.suppress(OSError):
                if path.is_file():
                    path.unlink()
                    removed.append(path.name)

    deleted = await asyncio.to_thread(state.store.delete, event_id)
    return {
        "status": "success" if deleted else "error",
        "event_id": event_id,
        "files_removed": removed,
    }


# --------------------------------------------------------------------- helpers
async def _require_event(state: AppState, event_id: str) -> EventRecord:
    record = await asyncio.to_thread(state.store.get, event_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")
    return record


def _existing_file(raw: str | None, kind: str) -> Path:
    """Resolve a stored artifact path, 410 when it has been removed from disk."""
    if not raw:
        raise HTTPException(status_code=404, detail=f"no {kind} recorded for this event")
    path = Path(raw)
    if not path.is_file():
        raise HTTPException(
            status_code=410,
            detail=f"{kind} is no longer on disk at {path}",
        )
    return path
