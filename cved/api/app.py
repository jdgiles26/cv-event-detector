"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TextIO

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import Settings, get_settings
from ..store.startup import (
    apply_startup_retention,
    resolve_pending_reviews,
    run_resumed_reviews,
)
from ..telemetry.tracing import configure_tracing, instrument_fastapi
from .routes import events, health, pipelines, streams
from .state import AppState, build_state

logger = logging.getLogger(__name__)

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def configure_logging(settings: Settings, stream: TextIO | None = None) -> None:
    """Set up logging once, honouring ``CVED_LOG_LEVEL`` and ``CVED_LOG_JSON``.

    ``stream`` defaults to stdout, which is what a container log collector
    expects. CLI subcommands that print machine-readable output pass stderr, so
    log lines cannot corrupt what the caller is parsing.
    """
    if settings.log_json:
        fmt = '{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'
    else:
        fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter(fmt))
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    # OpenCV and multipart are noisy at DEBUG and say nothing useful.
    logging.getLogger("python_multipart").setLevel(logging.WARNING)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application.

    Accepting ``settings`` makes the app constructible with an isolated
    configuration, which is how the tests run it against temporary directories
    without touching the process environment.
    """
    resolved = settings or get_settings()
    configure_logging(resolved)
    configure_tracing(
        enabled=resolved.otel_enabled,
        service_name=resolved.otel_service_name,
        version=__version__,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state: AppState = build_state(resolved)
        loop = asyncio.get_running_loop()
        state.bus.bind_loop(loop)
        state.manager.bind_loop(loop)
        app.state.cved = state

        # Load the detector up front: a misconfigured model should be visible
        # at startup, not on the first stream an operator submits.
        try:
            info = await asyncio.to_thread(state.manager.warm_up)
            logger.info(
                "Detector warm: %s on %s",
                info["detector"],
                ", ".join(info["providers"]) or "unknown provider",
            )
        except Exception as exc:
            logger.error(
                "Detector failed to load (%s). The service is up but /ready will "
                "report not_ready and streams will be refused until this is fixed.",
                exc,
            )

        # Reconcile what a previous run left behind, before serving traffic.
        # Both of these exercise store methods that had no caller at all, so a
        # restart used to strand reviews at "pending" forever and the event
        # table grew without bound on any camera left running.
        try:
            pruned = await asyncio.to_thread(
                apply_startup_retention, state.store, resolved.event_retention
            )
            if pruned:
                logger.info("Retention removed %d event(s) at startup", pruned)
        except Exception as exc:
            logger.error("Retention failed at startup (%s); continuing", exc)

        resumed_task: asyncio.Task[None] | None = None
        try:
            resolution = await asyncio.to_thread(
                resolve_pending_reviews, state.store, state.reviewer
            )
            if resolution.resumable and state.reviewer is not None:
                # Re-reviewing can take tens of seconds per event on a CPU-only
                # host, so it runs alongside the service rather than delaying
                # readiness.
                resumed_task = asyncio.create_task(
                    run_resumed_reviews(state.store, state.reviewer, resolution.resumable)
                )
        except Exception as exc:
            logger.error("Could not reconcile pending reviews (%s); continuing", exc)

        logger.info(
            "CV Event Detector %s listening on %s:%d (output=%s)",
            __version__,
            resolved.host,
            resolved.port,
            resolved.output_dir,
        )
        try:
            yield
        finally:
            logger.info("Shutting down; stopping streams...")
            if resumed_task is not None and not resumed_task.done():
                resumed_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await resumed_task
            await asyncio.to_thread(state.shutdown)

    app = FastAPI(
        title="CV Event Detector",
        description=(
            "Portable computer-vision event detection with local open-source "
            "model review. Runs on Apple Silicon (CoreML), NVIDIA (CUDA) and "
            "CPU-only hosts."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(pipelines.router)
    app.include_router(streams.router)
    app.include_router(events.router)

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

        # response_model=None: the handler returns one of two Response types,
        # which FastAPI must not try to turn into a Pydantic response model.
        @app.get("/", include_in_schema=False, response_model=None)
        async def root() -> FileResponse | RedirectResponse:
            index = UI_DIR / "index.html"
            if index.is_file():
                return FileResponse(index)
            return RedirectResponse("/docs")
    else:  # pragma: no cover - UI is shipped with the package

        @app.get("/", include_in_schema=False)
        async def root_fallback() -> RedirectResponse:
            return RedirectResponse("/docs")

    instrument_fastapi(app)
    return app


def build() -> FastAPI:
    """Factory entrypoint for ``uvicorn cved.api.app:build --factory``."""
    return create_app()
