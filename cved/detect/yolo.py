"""Ultralytics-style YOLO ONNX detector (YOLOv8 / v9 / v10 / v11 layout).

Opt-in backend for operators who already have an Ultralytics export. These
graphs emit ``[1, 4 + num_classes, anchors]``: boxes are ``cxcywh`` already in
input-pixel space, there is no separate objectness channel, and the input is
RGB scaled to ``0..1`` behind a centred letterbox.

.. warning::
   Ultralytics models and their pretrained weights are **AGPL-3.0**. No weights
   are pinned in :mod:`cved.detect.weights` for this family; point
   ``CVED_DETECTOR`` at a file you have the right to use, e.g.
   ``onnx:/models/yolov8n.onnx``. The Apache-2.0 YOLOX backend is the default
   precisely so the shipped configuration carries no copyleft obligation.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .base import COCO_CLASSES, Detection, DetectorError
from .runtime import create_session, graph_input_size, nms_per_class

logger = logging.getLogger(__name__)

_PAD_VALUE = 114


def letterbox_centered(
    frame: np.ndarray, target: tuple[int, int]
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Centred letterbox. Returns the blob, the scale and the ``(dw, dh)`` pad."""
    height, width = target
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    source_h, source_w = frame.shape[:2]
    if source_h == 0 or source_w == 0:
        raise DetectorError("Received an empty frame")

    scale = min(height / source_h, width / source_w)
    resized_w, resized_h = int(round(source_w * scale)), int(round(source_h * scale))
    resized_w, resized_h = min(resized_w, width), min(resized_h, height)
    pad_w = (width - resized_w) / 2.0
    pad_h = (height - resized_h) / 2.0

    canvas = np.full((height, width, 3), _PAD_VALUE, dtype=np.uint8)
    top, left = int(round(pad_h)), int(round(pad_w))
    canvas[top : top + resized_h, left : left + resized_w] = cv2.resize(
        frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return blob, scale, (float(left), float(top))


class UltralyticsYoloDetector:
    """Detector for Ultralytics-exported YOLO ONNX graphs."""

    def __init__(
        self,
        model_path: Path,
        *,
        name: str = "yolo",
        class_names: Sequence[str] = COCO_CLASSES,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        providers: Sequence[str] | None = None,
        intra_threads: int = 0,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        self.name = name
        self.class_names = tuple(class_names)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.model_path = model_path

        self._session = create_session(model_path, providers=providers, intra_threads=intra_threads)
        self._input_name = self._session.get_inputs()[0].name
        self.input_size = graph_input_size(self._session, input_size)
        self._lock = threading.Lock()
        logger.info(
            "Ultralytics-family model loaded: %s. Note these weights are "
            "typically AGPL-3.0 licensed.",
            model_path.name,
        )

    @property
    def providers(self) -> list[str]:
        return list(self._session.get_providers())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        blob, scale, pad = letterbox_centered(frame, self.input_size)
        with self._lock:
            raw = self._session.run(None, {self._input_name: blob[None]})[0]
        return self._postprocess(raw, scale, pad, frame.shape[:2])

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]

    def _postprocess(
        self,
        raw: np.ndarray,
        scale: float,
        pad: tuple[float, float],
        source_shape: tuple[int, int],
    ) -> list[Detection]:
        predictions = np.asarray(raw, dtype=np.float32)
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise DetectorError(f"Unexpected YOLO output shape {raw.shape}")

        # Channels-first [4 + C, anchors] -> [anchors, 4 + C].
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.transpose()

        if predictions.shape[1] < 5:
            raise DetectorError(f"Unexpected YOLO output shape {raw.shape}")

        boxes = predictions[:, :4]
        class_scores = predictions[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(predictions.shape[0]), class_ids]

        above = np.flatnonzero(scores >= self.conf_threshold)
        if above.size == 0:
            return []
        boxes, scores, class_ids = boxes[above], scores[above], class_ids[above]

        pad_w, pad_h = pad
        inv = 1.0 / scale if scale > 0 else 1.0
        xywh = np.empty_like(boxes)
        xywh[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2.0 - pad_w) * inv
        xywh[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2.0 - pad_h) * inv
        xywh[:, 2] = boxes[:, 2] * inv
        xywh[:, 3] = boxes[:, 3] * inv

        keep = nms_per_class(
            xywh,
            scores,
            class_ids,
            score_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
        )
        if not keep:
            return []

        source_h, source_w = source_shape
        detections: list[Detection] = []
        for index in keep:
            x, y, w, h = (float(v) for v in xywh[index])
            x1 = max(0.0, min(x, source_w - 1.0))
            y1 = max(0.0, min(y, source_h - 1.0))
            x2 = max(0.0, min(x + w, float(source_w)))
            y2 = max(0.0, min(y + h, float(source_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(class_ids[index])
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(scores[index]),
                    class_id=class_id,
                    class_name=self.class_names[class_id]
                    if class_id < len(self.class_names)
                    else f"class_{class_id}",
                )
            )
        return detections
