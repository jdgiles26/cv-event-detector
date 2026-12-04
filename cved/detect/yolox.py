"""YOLOX ONNX detector (Apache-2.0 weights).

Implements the authentic YOLOX pre- and post-processing contract:

* **Preprocess** — letterbox into a 114-filled canvas anchored top-left, keeping
  aspect ratio. No ``/255`` scaling and no mean/std normalisation; YOLOX's
  released ONNX graphs take raw 0-255 values in OpenCV's native BGR order.
* **Decode** — the graph emits grid-relative centres and log-scale sizes, so
  ``xy = (xy + grid) * stride`` and ``wh = exp(wh) * stride``.
* **Score** — objectness multiplied by the class probability. Sigmoid is already
  applied inside the exported graph, so it must not be applied again here.

Verified end-to-end against the reference COCO images: ``dog.jpg`` yields
dog/bicycle/car and ``bus.jpg`` yields bus plus three people, both with
plausible boxes.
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
_CANDIDATE_STRIDES: tuple[tuple[int, ...], ...] = ((8, 16, 32), (8, 16, 32, 64))


def letterbox(frame: np.ndarray, target: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize ``frame`` into a padded ``target`` canvas, returning the scale.

    The image is placed at the top-left corner, matching YOLOX's ``preproc``, so
    boxes map back to source coordinates by a single division by the scale.
    """
    height, width = target
    canvas = np.full((height, width, 3), _PAD_VALUE, dtype=np.uint8)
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
    canvas[:resized_h, :resized_w] = cv2.resize(
        frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    return blob, scale


def _build_grids(target: tuple[int, int], anchors: int) -> tuple[np.ndarray, np.ndarray]:
    """Build the YOLOX anchor grid and matching stride vector."""
    height, width = target
    for strides in _CANDIDATE_STRIDES:
        total = sum((height // s) * (width // s) for s in strides)
        if total != anchors:
            continue
        grids, expanded = [], []
        for stride in strides:
            hsize, wsize = height // stride, width // stride
            yv, xv = np.meshgrid(np.arange(hsize), np.arange(wsize), indexing="ij")
            grids.append(np.stack((xv, yv), axis=2).reshape(1, -1, 2))
            expanded.append(np.full((1, hsize * wsize, 1), stride, dtype=np.float32))
        return (
            np.concatenate(grids, axis=1).astype(np.float32),
            np.concatenate(expanded, axis=1),
        )

    raise DetectorError(
        f"Cannot derive YOLOX strides for input {height}x{width} with {anchors} "
        "anchors. The model may not be a YOLOX export."
    )


class YoloxDetector:
    """Closed-set COCO detector backed by a YOLOX ONNX graph."""

    def __init__(
        self,
        model_path: Path,
        *,
        name: str = "yolox",
        class_names: Sequence[str] = COCO_CLASSES,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        providers: Sequence[str] | None = None,
        intra_threads: int = 0,
        input_size: tuple[int, int] = (416, 416),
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
        self._grids: tuple[np.ndarray, np.ndarray] | None = None
        self._lock = threading.Lock()

        expected = 5 + len(self.class_names)
        output_shape = self._session.get_outputs()[0].shape
        if (
            len(output_shape) == 3
            and isinstance(output_shape[2], int)
            and output_shape[2] != expected
        ):
            raise DetectorError(
                f"{model_path.name} emits {output_shape[2]} channels but "
                f"{len(self.class_names)} classes implies {expected}. "
                "Set the matching class list for this model."
            )

    # ------------------------------------------------------------------ public
    @property
    def providers(self) -> list[str]:
        return list(self._session.get_providers())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on one BGR frame."""
        blob, scale = letterbox(frame, self.input_size)
        with self._lock:
            raw = self._session.run(None, {self._input_name: blob[None]})[0]
        return self._postprocess(raw, scale, frame.shape[:2])

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]

    # ----------------------------------------------------------------- private
    def _postprocess(
        self, raw: np.ndarray, scale: float, source_shape: tuple[int, int]
    ) -> list[Detection]:
        predictions = np.asarray(raw, dtype=np.float32)
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2 or predictions.shape[1] < 6:
            raise DetectorError(f"Unexpected YOLOX output shape {raw.shape}")

        anchors = predictions.shape[0]
        if self._grids is None or self._grids[0].shape[1] != anchors:
            self._grids = _build_grids(self.input_size, anchors)
        grid, stride = self._grids

        boxes = predictions[:, :4].copy()
        boxes[:, :2] = (boxes[:, :2] + grid[0]) * stride[0]
        boxes[:, 2:4] = np.exp(np.clip(boxes[:, 2:4], -20.0, 20.0)) * stride[0]

        objectness = predictions[:, 4]
        class_scores = predictions[:, 5:]
        class_ids = class_scores.argmax(axis=1)
        scores = objectness * class_scores[np.arange(anchors), class_ids]

        above = np.flatnonzero(scores >= self.conf_threshold)
        if above.size == 0:
            return []
        boxes, scores, class_ids = boxes[above], scores[above], class_ids[above]

        # cxcywh (letterbox space) -> xywh (source space) for NMS.
        inv = 1.0 / scale if scale > 0 else 1.0
        xywh = np.empty_like(boxes)
        xywh[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2.0) * inv
        xywh[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2.0) * inv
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
