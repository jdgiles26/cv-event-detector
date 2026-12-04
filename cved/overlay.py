"""Frame annotation for clips, the live preview and review keyframes."""

from __future__ import annotations

import colorsys
from collections.abc import Sequence

import cv2
import numpy as np

from .detect.base import Detection
from .events.zones import ZoneSet

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_ZONE_COLOR = (255, 196, 0)


def track_color(track_id: int | None, class_id: int = 0) -> tuple[int, int, int]:
    """Stable, well-separated BGR colour per track (falling back to class).

    Uses the golden-angle hue sequence so consecutive ids are visually distinct
    instead of near-identical neighbouring hues.
    """
    seed = track_id if track_id is not None else class_id + 1000
    hue = (seed * 0.61803398875) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 0.98)
    return (int(blue * 255), int(green * 255), int(red * 255))


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[Detection],
    *,
    zones: ZoneSet | None = None,
    status: str | None = None,
    recording: bool = False,
    copy: bool = True,
) -> np.ndarray:
    """Draw boxes, labels, zones and a status banner onto a BGR frame."""
    canvas = frame.copy() if copy else frame
    height, width = canvas.shape[:2]

    if zones:
        overlay = canvas.copy()
        for zone in zones.zones:
            polygon = zone.as_array((height, width))
            if polygon.shape[0] >= 3:
                cv2.fillPoly(overlay, [polygon], _ZONE_COLOR)
                cv2.polylines(canvas, [polygon], True, _ZONE_COLOR, 2)
                label_at = tuple(int(v) for v in polygon[0])
                cv2.putText(
                    canvas,
                    zone.name,
                    (label_at[0] + 4, label_at[1] + 18),
                    _FONT,
                    0.5,
                    _ZONE_COLOR,
                    1,
                    cv2.LINE_AA,
                )
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)

    for detection in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox)
        color = track_color(detection.track_id, detection.class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        label = detection.class_name
        if detection.track_id is not None:
            label += f" #{detection.track_id}"
        label += f" {detection.confidence:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, 0.5, 1)
        top = max(0, y1 - text_h - baseline - 4)
        cv2.rectangle(canvas, (x1, top), (min(width, x1 + text_w + 8), y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y1 - baseline - 2),
            _FONT,
            0.5,
            (16, 16, 16),
            1,
            cv2.LINE_AA,
        )

    if status:
        (text_w, text_h), baseline = cv2.getTextSize(status, _FONT, 0.6, 2)
        cv2.rectangle(canvas, (0, 0), (text_w + 20, text_h + baseline + 14), (18, 18, 24), -1)
        cv2.putText(canvas, status, (10, text_h + 8), _FONT, 0.6, (240, 240, 245), 2, cv2.LINE_AA)

    if recording:
        cv2.circle(canvas, (width - 28, 26), 9, (60, 60, 240), -1, cv2.LINE_AA)
        cv2.putText(canvas, "REC", (width - 86, 33), _FONT, 0.6, (60, 60, 240), 2, cv2.LINE_AA)

    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR frame as JPEG bytes.

    Event buffers hold encoded frames rather than raw arrays, which is what
    keeps a multi-second 1080p event inside tens of megabytes.
    """
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


def downscale(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink a frame to at most ``max_width``, preserving aspect ratio."""
    height, width = frame.shape[:2]
    if width <= max_width or max_width <= 0:
        return frame
    scale = max_width / width
    return cv2.resize(
        frame, (max_width, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA
    )
