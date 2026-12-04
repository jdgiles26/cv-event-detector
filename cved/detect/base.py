"""Detector interface shared by every backend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

# The 80 COCO classes, in the channel order used by every detector in this
# package. Keeping one authoritative copy avoids the class-id drift that occurs
# when each backend carries its own list.
COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


@dataclass(slots=True)
class Detection:
    """A single detected object in source-image pixel coordinates."""

    bbox: tuple[float, float, float, float]
    """Axis-aligned box as ``(x1, y1, x2, y2)``."""

    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the on-disk metadata shape used by the event reviewer."""
        x1, y1, x2, y2 = self.bbox
        return {
            "id": self.track_id,
            "type": self.class_name,
            "conf": round(float(self.confidence), 4),
            "bbox": {
                "lX": round(float(x1), 2),
                "tY": round(float(y1), 2),
                "rX": round(float(x2), 2),
                "bY": round(float(y2), 2),
            },
            **({"attributes": self.attributes} if self.attributes else {}),
        }

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Detector(Protocol):
    """Minimal contract every detection backend satisfies."""

    name: str
    class_names: Sequence[str]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on one BGR frame and return detections."""
        ...

    def close(self) -> None:
        """Release native resources held by the backend."""
        ...


class DetectorError(RuntimeError):
    """Raised when a detector cannot be constructed or cannot run."""
