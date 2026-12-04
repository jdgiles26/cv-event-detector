"""Weight registry and checksum verification.

These tests exist because the launch script this release replaces downloaded
from a URL that returns HTTP 404 and wrote the nine-byte error body to disk as
``yolov8n.onnx``. Nothing noticed, and detection silently degraded to
heuristics. Corruption must now be loud.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cved.detect.weights import (
    DEFAULT_WEIGHT,
    REGISTRY,
    WeightError,
    available_weights,
    resolve_weights,
    sha256_file,
)


def test_registry_entries_are_fully_specified() -> None:
    assert DEFAULT_WEIGHT in REGISTRY
    for name, spec in REGISTRY.items():
        assert spec.name == name
        assert len(spec.sha256) == 64, f"{name} needs a pinned SHA-256"
        assert spec.url.startswith("https://"), f"{name} must be fetched over TLS"
        assert spec.size_bytes > 0
        assert spec.family in {"yolox", "yolo"}
        assert spec.license, f"{name} must declare a licence"


def test_default_weight_is_permissively_licensed() -> None:
    """The shipped default must not impose copyleft obligations."""
    assert REGISTRY[DEFAULT_WEIGHT].license == "Apache-2.0"


def test_available_weights_sorted_by_size() -> None:
    sizes = [spec.size_bytes for spec in available_weights()]
    assert sizes == sorted(sizes)


def test_resolve_cached_weights_verifies_checksum(weights_dir: Path) -> None:
    path, spec = resolve_weights(DEFAULT_WEIGHT, weights_dir, allow_download=False)
    assert path.is_file()
    assert spec is not None
    assert sha256_file(path) == spec.sha256


def test_corrupt_cached_weights_are_replaced_or_rejected(weights_dir: Path, tmp_path: Path) -> None:
    """A truncated file must never be handed to the detector."""
    spec = REGISTRY[DEFAULT_WEIGHT]
    staging = tmp_path / "weights"
    staging.mkdir()
    corrupt = staging / spec.filename
    # Exactly the failure the old script produced: an HTTP error body on disk.
    corrupt.write_bytes(b"Not Found")

    with pytest.raises(WeightError) as excinfo:
        resolve_weights(DEFAULT_WEIGHT, staging, allow_download=False)

    message = str(excinfo.value)
    assert "not present" in message or "Checksum" in message
    # The corrupt file must not survive as a usable model.
    assert not corrupt.is_file() or sha256_file(corrupt) != spec.sha256


def test_unknown_detector_name_is_actionable(tmp_path: Path) -> None:
    with pytest.raises(WeightError) as excinfo:
        resolve_weights("definitely-not-a-model", tmp_path)
    message = str(excinfo.value)
    assert "Unknown detector" in message
    assert "yolox-nano" in message, "the error should list valid choices"


def test_explicit_path_is_used_verbatim(tmp_path: Path, weights_dir: Path) -> None:
    """An operator-supplied model bypasses the registry, with no spec."""
    source = weights_dir / REGISTRY[DEFAULT_WEIGHT].filename
    path, spec = resolve_weights(f"onnx:{source}", tmp_path)
    assert path == source
    assert spec is None


def test_missing_explicit_path_raises(tmp_path: Path) -> None:
    with pytest.raises(WeightError):
        resolve_weights(f"onnx:{tmp_path / 'absent.onnx'}", tmp_path)


def test_download_disabled_explains_how_to_proceed(tmp_path: Path) -> None:
    with pytest.raises(WeightError) as excinfo:
        resolve_weights(DEFAULT_WEIGHT, tmp_path / "empty", allow_download=False)
    assert "downloads are disabled" in str(excinfo.value)
