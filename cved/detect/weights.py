"""Model weight registry with checksum-verified downloads.

The previous launch script fetched weights from a URL that returns HTTP 404 and
wrote the nine-byte error body to disk as ``yolov8n.onnx``, so inference silently
fell back to heuristics. Every entry here is therefore pinned to a SHA-256 digest
that is verified after download and again on load; a mismatch raises instead of
leaving a corrupt file in the cache.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_CHUNK = 1 << 20
_DOWNLOAD_TIMEOUT = 300


@dataclass(frozen=True, slots=True)
class WeightSpec:
    """A downloadable, checksum-pinned detector weight file."""

    name: str
    family: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    input_size: tuple[int, int]
    license: str
    source: str
    notes: str = ""


# YOLOX is Apache-2.0, which is why it is the default family here: the
# Ultralytics YOLOv8/v10/v11 weights the repository previously pointed at are
# AGPL-3.0 and impose copyleft obligations on anything that ships them.
REGISTRY: dict[str, WeightSpec] = {
    "yolox-nano": WeightSpec(
        name="yolox-nano",
        family="yolox",
        filename="yolox_nano.onnx",
        url=(
            "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
            "0.1.1rc0/yolox_nano.onnx"
        ),
        sha256="c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        size_bytes=3_659_407,
        input_size=(416, 416),
        license="Apache-2.0",
        source="https://github.com/Megvii-BaseDetection/YOLOX",
        notes="3.6 MB. Default: fastest usable COCO detector on CPU-only hosts.",
    ),
    "yolox-tiny": WeightSpec(
        name="yolox-tiny",
        family="yolox",
        filename="yolox_tiny.onnx",
        url=(
            "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
            "0.1.1rc0/yolox_tiny.onnx"
        ),
        sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
        size_bytes=20_219_662,
        input_size=(416, 416),
        license="Apache-2.0",
        source="https://github.com/Megvii-BaseDetection/YOLOX",
        notes="Better small-object recall than nano at ~2x the compute.",
    ),
    "yolox-s": WeightSpec(
        name="yolox-s",
        family="yolox",
        filename="yolox_s.onnx",
        url=(
            "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
        ),
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        size_bytes=35_858_002,
        input_size=(640, 640),
        license="Apache-2.0",
        source="https://github.com/Megvii-BaseDetection/YOLOX",
        notes="640x640. Recommended when a GPU or >=8 vCPU is available.",
    ),
}

DEFAULT_WEIGHT = "yolox-nano"


class WeightError(RuntimeError):
    """Raised when a weight file is missing, untrusted or corrupt."""


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 so large weights are not read into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_weights() -> list[WeightSpec]:
    return sorted(REGISTRY.values(), key=lambda spec: spec.size_bytes)


def _verify(path: Path, spec: WeightSpec) -> None:
    actual = sha256_file(path)
    if actual != spec.sha256:
        raise WeightError(
            f"Checksum mismatch for {spec.name} at {path}: "
            f"expected {spec.sha256}, got {actual}. "
            "Delete the file and retry, or point CVED_DETECTOR at a local model."
        )


def _download(spec: WeightSpec, destination: Path) -> None:
    """Download to a temporary file, verify, then atomically move into place."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Downloading detector weights %s (%.1f MB) from %s",
        spec.name,
        spec.size_bytes / 1e6,
        spec.url,
    )
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=f".{spec.filename}.", suffix=".part"
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        request = urllib.request.Request(
            spec.url,
            headers={"Accept": "application/octet-stream", "User-Agent": "cv-event-detector"},
        )
        with urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise WeightError(f"{spec.url} returned HTTP {status}")
            with tmp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle, _CHUNK)
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise WeightError(f"{spec.url} returned HTTP {exc.code} ({exc.reason})") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise WeightError(f"Failed to download {spec.url}: {exc}") from exc

    try:
        _verify(tmp_path, spec)
    except WeightError:
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(destination)
    logger.info("Detector weights ready: %s", destination)


def resolve_weights(
    name: str,
    weights_dir: Path,
    *,
    allow_download: bool = True,
    verify_cached: bool = True,
) -> tuple[Path, WeightSpec | None]:
    """Resolve a detector name to a local ONNX file.

    ``name`` is either a registry key (``yolox-nano``), an explicit local model
    (``onnx:/path/to/model.onnx``) or a bare filesystem path. Registry entries
    are downloaded on first use and checksum-verified; explicit paths are used
    as given, which is the escape hatch for custom or commercially licensed
    models that cannot be pinned here.

    Returns the file path and the registry spec, or ``None`` for explicit paths.
    """
    if name.startswith("onnx:"):
        name = name[len("onnx:") :]

    spec = REGISTRY.get(name)
    if spec is None:
        candidate = Path(name).expanduser()
        if candidate.is_file():
            return candidate, None
        known = ", ".join(sorted(REGISTRY))
        raise WeightError(
            f"Unknown detector '{name}'. Use one of: {known}; "
            "or pass an existing path such as 'onnx:/models/custom.onnx'."
        )

    destination = weights_dir.expanduser() / spec.filename
    if destination.is_file():
        if verify_cached:
            try:
                _verify(destination, spec)
            except WeightError:
                logger.warning("Cached weights %s are corrupt; re-downloading.", destination)
                destination.unlink(missing_ok=True)
            else:
                return destination, spec
        else:
            return destination, spec

    if not allow_download:
        raise WeightError(
            f"Weights for '{name}' are not present at {destination} and "
            "downloads are disabled (CVED_ALLOW_WEIGHT_DOWNLOAD=false). "
            "Pre-seed the file or enable downloads."
        )

    _download(spec, destination)
    return destination, spec
