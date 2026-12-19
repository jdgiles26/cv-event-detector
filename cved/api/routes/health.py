"""Health, readiness, metrics and capability endpoints."""

from __future__ import annotations

import asyncio
import platform
import sys
from typing import Any

from fastapi import APIRouter, Depends, Response

from ... import __version__
from ...detect.registry import describe_available
from ...telemetry.tracing import tracing_enabled
from ..state import AppState, describe_runtime, get_state, require_api_key

router = APIRouter(tags=["system"])


@router.get("/health", summary="Liveness and rolled-up status")
async def health(state: AppState = Depends(get_state)) -> dict[str, Any]:
    """Always answers 200 while the process is alive.

    Container orchestrators use this as a liveness probe, so it must not fail
    because an optional dependency (the reviewer, say) is unavailable. The
    detail is in the body; use ``/ready`` for a gating check.
    """
    detector = describe_runtime(state)
    statistics = await asyncio.to_thread(state.store.statistics)
    workers = state.manager.list()

    review: dict[str, Any] = {"enabled": state.settings.review_enabled}
    if state.reviewer is not None:
        review.update(state.reviewer.snapshot())

    return {
        "status": "healthy" if detector.get("loaded") else "degraded",
        "version": __version__,
        "detector": detector,
        "streams": {
            "total": len(workers),
            "active": state.manager.active_count(),
            "states": _count_states(workers),
        },
        "events": statistics,
        "review": review,
        "tracing_enabled": tracing_enabled(),
        "uptime_seconds": round(state.uptime_seconds, 3),
    }


@router.get("/ready", summary="Readiness probe")
async def ready(response: Response, state: AppState = Depends(get_state)) -> dict[str, Any]:
    """Returns 503 until the detector is loaded and the store is writable."""
    detector = describe_runtime(state)
    # output_dir.is_dir() proved neither that the database was where
    # CVED_DB_PATH said nor that its directory was writable, so a read-only
    # store reported ready and failed on the first insert instead.
    checks = {
        "detector_loaded": bool(detector.get("loaded")),
        "store_writable": await asyncio.to_thread(state.store.healthy),
    }
    ok = all(checks.values())
    if not ok:
        response.status_code = 503
    return {
        "status": "ready" if ok else "not_ready",
        "checks": checks,
        "detail": detector.get("error"),
    }


@router.get("/metrics", summary="Prometheus metrics", include_in_schema=False)
async def metrics(state: AppState = Depends(get_state)) -> Response:
    if not state.settings.metrics_enabled:
        return Response(status_code=404, content="metrics are disabled")
    body, content_type = state.metrics.render()
    return Response(content=body, media_type=content_type)


# Guarded individually: this router also carries the unauthenticated probes,
# so the dependency cannot be attached to the router as a whole.
@router.get(
    "/api/detectors",
    summary="Available detector weights",
    dependencies=[Depends(require_api_key)],
)
async def detectors(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return {
        "status": "success",
        "configured": state.settings.detector,
        "active": describe_runtime(state),
        "available": describe_available(),
        "note": (
            "Pass an explicit model with CVED_DETECTOR='onnx:/path/model.onnx'. "
            "Registered weights are Apache-2.0 and checksum-verified on download."
        ),
    }


@router.get(
    "/api/system",
    summary="Effective configuration and environment",
    dependencies=[Depends(require_api_key)],
)
async def system(state: AppState = Depends(get_state)) -> dict[str, Any]:
    settings = state.settings
    llm: dict[str, Any] = {"enabled": settings.review_enabled}
    if state.llm_client is not None:
        llm.update(await state.llm_client.health())

    return {
        "status": "success",
        "version": __version__,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "detector": describe_runtime(state),
        "llm": llm,
        "settings": {
            "detector": settings.detector,
            "conf_threshold": settings.conf_threshold,
            "iou_threshold": settings.iou_threshold,
            "min_event_objects": settings.min_event_objects,
            "pre_event_seconds": settings.pre_event_seconds,
            "post_event_seconds": settings.post_event_seconds,
            "min_clip_seconds": settings.min_clip_seconds,
            "max_clip_seconds": settings.max_clip_seconds,
            "event_cooldown_seconds": settings.event_cooldown_seconds,
            "frame_stride": settings.frame_stride,
            "overlay": settings.overlay,
            "preview_enabled": settings.preview_enabled,
            "review_enabled": settings.review_enabled,
            "review_keyframes": settings.review_keyframes,
            "review_max_retries": settings.review_max_retries,
            "output_dir": str(settings.output_dir),
            "weights_dir": str(settings.weights_dir),
            "metrics_enabled": settings.metrics_enabled,
            "otel_enabled": settings.otel_enabled,
            "auth_required": settings.api_key is not None,
        },
        "bus": state.bus.snapshot(),
    }


def _count_states(workers: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for worker in workers:
        key = worker.state.value
        counts[key] = counts.get(key, 0) + 1
    return counts
