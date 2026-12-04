"""Region-of-interest filtering.

The API has always accepted ``cv_params.gdino_rois`` but nothing consumed it, so
every detection anywhere in frame counted toward an event. Zones are now
enforced, which is what makes "three people at the loading door" expressible
instead of "three people somewhere on camera".

Two shapes are accepted:

* ``[x1, y1, x2, y2]`` — an axis-aligned rectangle (the legacy form).
* ``[[x, y], [x, y], ...]`` — an arbitrary polygon with three or more vertices.

Coordinates may be absolute pixels or normalised to ``0..1``; a zone whose every
value is ``<= 1.0`` is treated as normalised and scaled to the frame.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Zone:
    """A polygon within which detections are counted."""

    name: str
    points: tuple[tuple[float, float], ...]
    normalised: bool = False

    def as_array(self, frame_shape: tuple[int, int]) -> np.ndarray:
        """Return the polygon in absolute pixel coordinates."""
        height, width = frame_shape
        if self.normalised:
            scaled = [(x * width, y * height) for x, y in self.points]
        else:
            scaled = list(self.points)
        return np.asarray(scaled, dtype=np.int32)

    def contains(self, point: tuple[float, float], frame_shape: tuple[int, int]) -> bool:
        """Point-in-polygon test, inclusive of the boundary."""
        import cv2

        polygon = self.as_array(frame_shape)
        if polygon.shape[0] < 3:
            return False
        return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


class ZoneSet:
    """A collection of zones. An empty set accepts the whole frame."""

    def __init__(self, zones: Sequence[Zone] = ()) -> None:
        self.zones = tuple(zones)

    def __bool__(self) -> bool:
        return bool(self.zones)

    def __len__(self) -> int:
        return len(self.zones)

    def contains(self, point: tuple[float, float], frame_shape: tuple[int, int]) -> bool:
        if not self.zones:
            return True
        return any(zone.contains(point, frame_shape) for zone in self.zones)

    def which(self, point: tuple[float, float], frame_shape: tuple[int, int]) -> str | None:
        for zone in self.zones:
            if zone.contains(point, frame_shape):
                return zone.name
        return None

    def to_payload(self) -> list[dict[str, object]]:
        return [
            {
                "name": zone.name,
                "points": [list(point) for point in zone.points],
                "normalised": zone.normalised,
            }
            for zone in self.zones
        ]

    @classmethod
    def from_rois(cls, rois: Sequence[Sequence[float]] | None) -> ZoneSet:
        """Build a zone set from the legacy ``gdino_rois`` payload."""
        if not rois:
            return cls()

        zones: list[Zone] = []
        for index, roi in enumerate(rois):
            name = f"zone_{index + 1}"
            try:
                points = _parse_roi(roi)
            except (TypeError, ValueError) as exc:
                logger.warning("Ignoring malformed ROI %r: %s", roi, exc)
                continue
            if len(points) < 3:
                logger.warning("Ignoring ROI %r: fewer than 3 usable vertices", roi)
                continue
            flat = [value for point in points for value in point]
            normalised = bool(flat) and all(0.0 <= value <= 1.0 for value in flat)
            zones.append(Zone(name=name, points=tuple(points), normalised=normalised))
        return cls(zones)


def _parse_roi(roi: Sequence[float]) -> list[tuple[float, float]]:
    """Normalise one ROI entry into a vertex list."""
    values = list(roi)
    if not values:
        raise ValueError("empty ROI")

    # Polygon form: [[x, y], [x, y], ...]
    if all(isinstance(item, (list, tuple)) for item in values):
        points: list[tuple[float, float]] = []
        for item in values:
            pair = list(item)  # type: ignore[arg-type]
            if len(pair) != 2:
                raise ValueError("polygon vertices must be [x, y] pairs")
            points.append((float(pair[0]), float(pair[1])))
        return points

    numeric = [float(value) for value in values]

    # Rectangle form: [x1, y1, x2, y2]
    if len(numeric) == 4:
        x1, y1, x2, y2 = numeric
        left, right = min(x1, x2), max(x1, x2)
        top, bottom = min(y1, y2), max(y1, y2)
        return [(left, top), (right, top), (right, bottom), (left, bottom)]

    # Flat polygon form: [x1, y1, x2, y2, x3, y3, ...]
    if len(numeric) >= 6 and len(numeric) % 2 == 0:
        return [(numeric[i], numeric[i + 1]) for i in range(0, len(numeric), 2)]

    raise ValueError(f"cannot interpret {len(numeric)} coordinates as a region")
