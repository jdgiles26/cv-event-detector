"""Shared test fixtures.

Design rules for this suite:

* Real inference. The detector tests load the real ONNX graph and run it over a
  real photograph; there is no stand-in detector anywhere.
* Real I/O. Clips are encoded and decoded with OpenCV, events are written to a
  real SQLite database, and the API is exercised through a real ASGI transport.
* Honest skips. Anything needing the network or a model server is marked and
  skipped with a reason rather than quietly passing.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from cved.config import Settings
from cved.detect.weights import WeightError, resolve_weights
from cved.telemetry.metrics import reset_metrics

from .assets import cache_dir, reference_image
from .videogen import GeneratedVideo, make_empty_video, make_event_video


@pytest.fixture(scope="session")
def weights_dir() -> Path:
    """Directory containing checksum-verified detector weights.

    Downloads ``yolox-nano`` once per machine. This also covers the real
    download-and-verify path rather than testing it in isolation.
    """
    directory = cache_dir() / "weights"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        resolve_weights("yolox-nano", directory, allow_download=True)
    except WeightError as exc:
        pytest.skip(f"detector weights unavailable: {exc}")
    return directory


@pytest.fixture(scope="session")
def reference_photo() -> Path:
    try:
        return reference_image()
    except OSError as exc:
        pytest.skip(f"reference image unavailable: {exc}")


@pytest.fixture(autouse=True)
def _fresh_metrics() -> Iterator[None]:
    """Give every test its own metrics registry."""
    reset_metrics()
    yield


@pytest.fixture
def settings(tmp_path: Path, weights_dir: Path) -> Settings:
    """Settings isolated to a temporary directory."""
    return Settings(
        output_dir=tmp_path / "output",
        weights_dir=weights_dir,
        db_path=tmp_path / "output" / "events.db",
        detector="yolox-nano",
        conf_threshold=0.30,
        min_event_objects=2,
        pre_event_seconds=0.6,
        post_event_seconds=0.6,
        min_clip_seconds=0.3,
        max_clip_seconds=6.0,
        event_cooldown_seconds=0.4,
        review_enabled=False,
        metrics_enabled=True,
        allow_weight_download=False,
    )


@pytest.fixture
def detector(settings: Settings):
    """A real YOLOX detector backed by the cached weights."""
    from cved.detect.registry import build_detector

    instance = build_detector(settings)
    yield instance
    instance.close()


@pytest.fixture
def event_video(tmp_path: Path, reference_photo: Path) -> GeneratedVideo:
    """A video whose middle section contains two real, detectable objects."""
    return make_event_video(tmp_path / "event.mp4")


@pytest.fixture
def empty_video(tmp_path: Path) -> GeneratedVideo:
    """A video containing nothing a COCO detector recognises."""
    return make_empty_video(tmp_path / "empty.mp4")


@pytest.fixture
def llm_base_url() -> str:
    """Base URL of a reachable OpenAI-compatible server, or skip."""
    url = os.environ.get("CVED_TEST_LLM_BASE_URL")
    if not url:
        pytest.skip(
            "set CVED_TEST_LLM_BASE_URL to a running OpenAI-compatible server "
            "(for example http://localhost:11434/v1) to run this test"
        )
    return url


@pytest.fixture
def llm_client(llm_base_url: str):
    """A client pointed at the configured local model server."""
    from cved.review.client import VisionLlmClient

    return VisionLlmClient(
        llm_base_url,
        api_key=os.environ.get("CVED_TEST_LLM_API_KEY"),
        model=os.environ.get("CVED_TEST_LLM_VISION_MODEL", "qwen2.5vl:3b"),
        timeout=float(os.environ.get("CVED_TEST_LLM_TIMEOUT", "180")),
    )


@pytest.fixture
def sample_keyframes(reference_photo: Path) -> list[bytes]:
    """Three real JPEG frames, as the reviewer receives them."""
    import cv2

    from cved.overlay import encode_jpeg

    image = cv2.imread(str(reference_photo), cv2.IMREAD_COLOR)
    if image is None:  # pragma: no cover - guarded by reference_photo
        pytest.skip("reference photo could not be decoded")
    return [encode_jpeg(image, quality) for quality in (85, 80, 75)]
