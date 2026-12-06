"""Real detector inference.

Every assertion here runs the actual ONNX graph. The regression this guards is
specific: the implementation being replaced reported HOG person detections plus
Canny-contour blobs whose aspect ratio happened to fall between 1.5 and 4.0 as
``car``, so "detection" was never real.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cved.config import Settings
from cved.detect.base import COCO_CLASSES, Detection
from cved.detect.registry import build_detector
from cved.detect.yolox import letterbox

from .assets import DOG_BOX

pytestmark = pytest.mark.requires_network


def test_detector_loads_with_a_real_provider(detector) -> None:
    assert detector.name == "yolox-nano"
    assert detector.input_size == (416, 416)
    assert detector.providers, "a detector must report at least one provider"
    assert "CPUExecutionProvider" in detector.providers


def test_detects_the_known_objects_in_the_reference_photo(detector, reference_photo: Path) -> None:
    """The reference image contains a dog, a bicycle and a car/truck."""
    frame = cv2.imread(str(reference_photo))
    assert frame is not None

    detections = detector.detect(frame)
    found = {d.class_name for d in detections}

    assert "dog" in found
    assert "bicycle" in found
    assert found & {"car", "truck"}

    best = max((d for d in detections if d.class_name == "dog"), key=lambda d: d.confidence)
    assert best.confidence > 0.6


def test_boxes_are_inside_the_frame_and_well_formed(detector, reference_photo: Path) -> None:
    frame = cv2.imread(str(reference_photo))
    height, width = frame.shape[:2]

    for detection in detector.detect(frame):
        x1, y1, x2, y2 = detection.bbox
        assert 0.0 <= x1 < x2 <= width
        assert 0.0 <= y1 < y2 <= height
        assert detection.area > 0
        assert 0.0 <= detection.confidence <= 1.0
        assert detection.class_name == COCO_CLASSES[detection.class_id]


def test_detected_dog_box_matches_the_known_location(detector, reference_photo: Path) -> None:
    """Guards the decode and letterbox-inverse maths, not just that it runs."""
    frame = cv2.imread(str(reference_photo))
    dogs = [d for d in detector.detect(frame) if d.class_name == "dog"]
    assert dogs

    predicted = max(dogs, key=lambda d: d.confidence)
    expected = DOG_BOX

    # Intersection-over-union against the verified ground-truth box.
    px1, py1, px2, py2 = predicted.bbox
    ex1, ey1, ex2, ey2 = expected
    ix1, iy1 = max(px1, ex1), max(py1, ey1)
    ix2, iy2 = min(px2, ex2), min(py2, ey2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (px2 - px1) * (py2 - py1) + (ex2 - ex1) * (ey2 - ey1) - intersection

    assert union > 0
    assert intersection / union > 0.7, "decoded box drifted from the known location"


def test_blank_frame_produces_no_detections(detector) -> None:
    """A flat frame must yield nothing. The old contour heuristic did not."""
    blank = np.full((480, 854, 3), 96, dtype=np.uint8)
    assert detector.detect(blank) == []


def test_high_contrast_rectangles_are_not_reported_as_cars(detector) -> None:
    """The exact false-positive mode of the previous implementation.

    Rectangles with a 1.5-4.0 aspect ratio were emitted as ``car`` with 0.4
    confidence. A real model must not be fooled by drawn boxes.
    """
    frame = np.full((480, 854, 3), 40, dtype=np.uint8)
    for x in (40, 320, 600):
        cv2.rectangle(frame, (x, 180), (x + 200, 280), (255, 255, 255), -1)
        cv2.rectangle(frame, (x, 180), (x + 200, 280), (0, 0, 0), 3)

    assert [d for d in detector.detect(frame) if d.class_name == "car"] == []


def test_composited_real_objects_are_detected(detector, reference_photo: Path) -> None:
    """Crops pasted onto a synthetic scene still detect, which is what makes
    the generated test videos a valid end-to-end exercise."""
    source = cv2.imread(str(reference_photo))
    x1, y1, x2, y2 = DOG_BOX
    patch = source[y1:y2, x1:x2]

    frame = np.full((480, 854, 3), 78, dtype=np.uint8)
    placed = 0
    for x in (40, 430):
        if x + patch.shape[1] <= 854 and patch.shape[0] <= 480:
            frame[480 - patch.shape[0] :, x : x + patch.shape[1]] = patch
            placed += 1

    dogs = [d for d in detector.detect(frame) if d.class_name == "dog"]
    assert len(dogs) == placed


def test_confidence_threshold_is_honoured(settings: Settings, reference_photo: Path) -> None:
    frame = cv2.imread(str(reference_photo))

    permissive = build_detector(settings, conf_threshold=0.10)
    strict = build_detector(settings, conf_threshold=0.85)
    try:
        loose = permissive.detect(frame)
        tight = strict.detect(frame)
        assert len(loose) >= len(tight)
        assert all(d.confidence >= 0.85 for d in tight)
        assert all(d.confidence >= 0.10 for d in loose)
    finally:
        permissive.close()
        strict.close()


def test_grayscale_and_rgba_frames_are_accepted(detector, reference_photo: Path) -> None:
    """Capture sources vary; the preprocessor must normalise channel counts."""
    colour = cv2.imread(str(reference_photo))
    gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    rgba = cv2.cvtColor(colour, cv2.COLOR_BGR2BGRA)

    assert isinstance(detector.detect(gray), list)
    assert {d.class_name for d in detector.detect(rgba)} & {"dog", "bicycle"}


class TestLetterbox:
    """The YOLOX preprocessing contract: top-left placement, 114 padding."""

    def test_preserves_aspect_ratio_and_reports_scale(self) -> None:
        frame = np.full((300, 600, 3), 10, dtype=np.uint8)
        blob, scale = letterbox(frame, (416, 416))

        assert blob.shape == (3, 416, 416)
        assert scale == pytest.approx(416 / 600)

    def test_pads_with_114_not_zero(self) -> None:
        frame = np.full((100, 400, 3), 200, dtype=np.uint8)
        blob, _ = letterbox(frame, (416, 416))
        # The bottom rows are padding for a wide source image.
        assert blob[0, -1, -1] == pytest.approx(114.0)

    def test_values_are_not_normalised(self) -> None:
        """YOLOX graphs take raw 0-255 values; dividing by 255 breaks them."""
        frame = np.full((416, 416, 3), 200, dtype=np.uint8)
        blob, _ = letterbox(frame, (416, 416))
        assert blob.max() > 1.0

    def test_square_source_uses_the_whole_canvas(self) -> None:
        frame = np.full((416, 416, 3), 50, dtype=np.uint8)
        _, scale = letterbox(frame, (416, 416))
        assert scale == pytest.approx(1.0)


def test_detection_serialisation_shape() -> None:
    """Clip metadata consumers depend on this exact key layout."""
    detection = Detection(
        bbox=(10.0, 20.0, 110.0, 220.0),
        confidence=0.912345,
        class_id=0,
        class_name="person",
        track_id=7,
    )
    payload = detection.to_dict()

    assert payload["id"] == 7
    assert payload["type"] == "person"
    assert payload["conf"] == pytest.approx(0.9123, abs=1e-4)
    assert payload["bbox"] == {"lX": 10.0, "tY": 20.0, "rX": 110.0, "bY": 220.0}
    assert detection.centroid == (60.0, 120.0)
    assert detection.area == pytest.approx(100 * 200)
