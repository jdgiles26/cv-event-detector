"""Pipeline management endpoints (API-compatible with the previous service)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException

from ...manager import PipelineParams
from ..schemas import CreatePipelineRequest, CreatePipelineResponse
from ..state import AppState, get_state, require_api_key

logger = logging.getLogger(__name__)

# require_api_key is attached to the whole router, not to individual routes:
# the reads serve footage and configuration, so they need the same guard as
# the writes. /health, /ready and /metrics live on health.router, which has
# no such dependency, so probes keep working without a credential.
router = APIRouter(prefix="/api", tags=["pipelines"], dependencies=[Depends(require_api_key)])


@router.post(
    "/pipeline",
    response_model=CreatePipelineResponse,
    summary="Create a pipeline",
)
async def create_pipeline(
    request: CreatePipelineRequest, state: AppState = Depends(get_state)
) -> CreatePipelineResponse:
    """Create a pipeline definition.

    Mirrors the original contract, including reporting failures in the body with
    ``status: "error"`` rather than as an HTTP error.
    """
    try:
        pipeline = state.pipelines.create(
            name=request.name,
            type=request.type,
            endpoint_url=request.endpoint_url,
            config=request.config,
            params=PipelineParams(**request.params.resolve(state.pipelines.default_params)),
        )
    except Exception as exc:
        logger.exception("Pipeline creation failed")
        return CreatePipelineResponse(
            id="",
            status="error",
            message="Failed to create pipeline",
            error_code=500,
            error_details=str(exc),
        )

    return CreatePipelineResponse(
        id=pipeline.id,
        status="success",
        message="Pipeline created successfully",
        created_at=pipeline.created_at,
    )


@router.get("/pipelines", summary="List pipelines")
async def list_pipelines(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return {
        "status": "success",
        "pipelines": [pipeline.to_payload() for pipeline in state.pipelines.list()],
    }


@router.get("/pipelines/{pipeline_id}", summary="Get one pipeline")
async def get_pipeline(pipeline_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    pipeline = state.pipelines.get(pipeline_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail=f"pipeline {pipeline_id} not found")
    streams = [
        worker.snapshot()
        for worker in state.manager.list()
        if worker.config.pipeline_id == pipeline_id
    ]
    return {"status": "success", "pipeline": pipeline.to_payload(), "streams": streams}


@router.delete(
    "/pipeline",
    summary="Delete a pipeline",
)
async def delete_pipeline(
    payload: dict[str, Any] = Body(default_factory=dict),
    state: AppState = Depends(get_state),
) -> dict[str, Any]:
    """Delete a pipeline and stop any stream still attached to it."""
    pipeline_id = str(payload.get("pipeline_id") or payload.get("id") or "").strip()
    if not pipeline_id:
        raise HTTPException(status_code=422, detail="pipeline_id is required")

    if state.pipelines.get(pipeline_id) is None:
        raise HTTPException(status_code=404, detail=f"pipeline {pipeline_id} not found")

    stopped = [
        worker.config.stream_id
        for worker in state.manager.list()
        if worker.config.pipeline_id == pipeline_id
    ]
    for stream_id in stopped:
        state.manager.remove(stream_id)

    state.pipelines.delete(pipeline_id)
    return {
        "status": "success",
        "message": "Pipeline deleted",
        "pipeline_id": pipeline_id,
        "stopped_streams": stopped,
    }
