"""Test asset acquisition.

Model weights and reference images are fetched once into a cache directory
rather than committed, which keeps the repository small and means the tests
exercise the real checksum-verified download path in
:mod:`cved.detect.weights`.

The reference image is YOLOX's own ``dog.jpg`` from the Apache-2.0 YOLOX
repository. It is used instead of an Ultralytics sample so no AGPL-licensed
asset is needed to run the suite.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

DOG_IMAGE_URL = "https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/main/assets/dog.jpg"

# Boxes verified against yolox-nano on this exact image; the crops are reused to
# build deterministic test videos that produce genuine detections.
DOG_BOX = (133, 207, 326, 543)
CAR_BOX = (466, 78, 692, 171)

_DOWNLOAD_TIMEOUT = 120


def cache_dir() -> Path:
    """Directory holding downloaded test assets."""
    override = os.environ.get("CVED_TEST_CACHE_DIR")
    base = Path(override) if override else Path(__file__).resolve().parent / ".cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def fetch(url: str, filename: str) -> Path:
    """Download ``url`` into the cache unless it is already there.

    Raises :class:`OSError` when the asset cannot be obtained, which the
    fixtures translate into a skip so an offline run reports honestly rather
    than failing with a confusing error.
    """
    destination = cache_dir() / filename
    if destination.is_file() and destination.stat().st_size > 0:
        return destination

    request = urllib.request.Request(url, headers={"User-Agent": "cv-event-detector-tests"})
    try:
        with urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT) as response:
            if getattr(response, "status", 200) != 200:
                raise OSError(f"{url} returned HTTP {response.status}")
            payload = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise OSError(f"could not download {url}: {exc}") from exc

    if not payload:
        raise OSError(f"{url} returned an empty body")

    tmp = destination.with_suffix(destination.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(destination)
    return destination


def reference_image() -> Path:
    """Path to the cached reference photograph."""
    return fetch(DOG_IMAGE_URL, "dog.jpg")
