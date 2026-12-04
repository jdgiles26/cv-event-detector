"""Optional OpenTelemetry tracing.

Tracing is off by default and the OpenTelemetry packages are optional
dependencies, so :func:`span` is always safe to call: without the SDK (or with
``CVED_OTEL_ENABLED=false``) it is a no-op context manager and costs nothing.
Enable with ``CVED_OTEL_ENABLED=true`` plus the standard
``OTEL_EXPORTER_OTLP_ENDPOINT`` environment variable.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

_tracer: Any | None = None
_enabled = False


def configure_tracing(
    *, enabled: bool, service_name: str = "cv-event-detector", version: str = "0"
) -> bool:
    """Initialise tracing. Returns whether spans will actually be recorded."""
    global _tracer, _enabled

    _enabled = False
    _tracer = None
    if not enabled:
        return False

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning(
            "CVED_OTEL_ENABLED is set but the OpenTelemetry SDK is not installed. "
            "Install opentelemetry-sdk and "
            "opentelemetry-exporter-otlp-proto-http, or leave tracing disabled."
        )
        return False

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        exporter: Any = OTLPSpanExporter()
    except ImportError:
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        logger.warning("OTLP exporter unavailable; falling back to console spans.")
        exporter = ConsoleSpanExporter()

    resource = Resource.create({"service.name": service_name, "service.version": version})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    _tracer = trace.get_tracer(service_name)
    _enabled = True
    logger.info("OpenTelemetry tracing enabled for service '%s'", service_name)
    return True


def tracing_enabled() -> bool:
    return _enabled


@contextlib.contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """Record a span when tracing is on; otherwise do nothing measurable."""
    if not _enabled or _tracer is None:
        yield None
        return

    with _tracer.start_as_current_span(name) as active:
        for key, value in attributes.items():
            if value is not None:
                active.set_attribute(key, value)
        try:
            yield active
        except Exception as exc:
            active.record_exception(exc)
            raise


def instrument_fastapi(app: Any) -> bool:
    """Attach FastAPI auto-instrumentation when available."""
    if not _enabled:
        return False
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except ImportError:
        logger.debug("opentelemetry-instrumentation-fastapi not installed; skipping.")
        return False
    FastAPIInstrumentor.instrument_app(app)
    return True
