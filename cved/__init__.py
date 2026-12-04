"""CV Event Detector — portable, production-grade computer-vision event pipeline.

This package is the hardware-independent core of the CV Event Detector. It runs
on Apple Silicon (CoreML), NVIDIA (CUDA) and plain CPU hosts, which makes it the
path used for local macOS development and for CPU-only cloud VMs such as
exe.dev. The NVIDIA DeepStream pipeline in ``main.py`` remains the
high-throughput option on DeepStream-capable hosts and can reuse this package's
``review``, ``store`` and ``telemetry`` modules, none of which import DeepStream.

Layout
------
``config``     Typed settings (``CVED_*`` env vars, legacy names still honoured).
``detect``     Pluggable ONNX detector backends and the weight registry.
``track``      Multi-object tracking.
``events``     Event lifecycle state machine and clip writing.
``review``     Local open-source VLM review over an OpenAI-compatible endpoint.
``store``      Durable SQLite event store.
``telemetry``  Prometheus metrics and OpenTelemetry spans.
``api``        FastAPI application and the operator console.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "2.0.0"
