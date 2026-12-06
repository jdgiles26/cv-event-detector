"""Detector construction: name in, ready-to-use backend out."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from ..config import Settings
from .base import COCO_CLASSES, Detector, DetectorError
from .weights import REGISTRY, WeightError, resolve_weights
from .yolo import UltralyticsYoloDetector
from .yolox import YoloxDetector

logger = logging.getLogger(__name__)

_FAMILIES = {"yolox", "yolo"}


def _strip_family(name: str) -> tuple[str, str | None]:
    """Split an optional ``family:`` prefix from a detector specification."""
    working = name[len("onnx:") :] if name.startswith("onnx:") else name
    for family in _FAMILIES:
        prefix = f"{family}:"
        if working.startswith(prefix):
            return working[len(prefix) :], family
    return working, None


def _sniff_family(model_path: Path, num_classes: int) -> str:
    """Infer the decode contract from the graph's output shape.

    YOLOX emits ``[1, anchors, 5 + C]`` (objectness channel present) while the
    Ultralytics family emits ``[1, 4 + C, anchors]``.
    """
    try:
        import onnxruntime as ort

        meta = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        ).get_outputs()[0]
        shape = meta.shape
    except Exception as exc:  # pragma: no cover - malformed model
        raise DetectorError(f"Could not inspect {model_path}: {exc}") from exc

    if len(shape) == 3:
        last, middle = shape[2], shape[1]
        if isinstance(last, int) and last == num_classes + 5:
            return "yolox"
        if isinstance(middle, int) and middle == num_classes + 4:
            return "yolo"
        if isinstance(last, int) and last == num_classes + 4:
            return "yolo"

    logger.warning(
        "Could not infer the decode family for %s (output shape %s); assuming "
        "YOLOX. Use 'yolo:%s' to force the Ultralytics layout.",
        model_path.name,
        shape,
        model_path,
    )
    return "yolox"


def build_detector(
    settings: Settings,
    *,
    class_names: Sequence[str] = COCO_CLASSES,
    conf_threshold: float | None = None,
) -> Detector:
    """Construct the detector described by ``settings``.

    Raises :class:`DetectorError` or :class:`WeightError` with an actionable
    message rather than degrading to a placeholder detector. Silent degradation
    is what previously made the pipeline look functional while reporting
    heuristic contour guesses as ``car`` detections.
    """
    spec_name, forced_family = _strip_family(settings.detector)

    model_path, spec = resolve_weights(
        spec_name,
        settings.weights_dir,
        allow_download=settings.allow_weight_download,
    )

    family = forced_family or (spec.family if spec else None)
    if family is None:
        family = _sniff_family(model_path, len(class_names))

    input_size = spec.input_size if spec else (416, 416)
    name = spec.name if spec else f"{family}:{model_path.stem}"
    threshold = settings.conf_threshold if conf_threshold is None else conf_threshold

    common = {
        "name": name,
        "class_names": class_names,
        "conf_threshold": threshold,
        "iou_threshold": settings.iou_threshold,
        "max_detections": settings.max_detections,
        "providers": settings.detector_providers,
        "intra_threads": settings.detector_intra_threads,
        "input_size": input_size,
    }

    if family == "yolo":
        return UltralyticsYoloDetector(model_path, **common)
    return YoloxDetector(model_path, **common)


def describe_available() -> list[dict[str, object]]:
    """Registry contents, for the ``/api/detectors`` endpoint and the UI."""
    return [
        {
            "name": spec.name,
            "family": spec.family,
            "input_size": list(spec.input_size),
            "size_mb": round(spec.size_bytes / 1e6, 1),
            "license": spec.license,
            "source": spec.source,
            "notes": spec.notes,
        }
        for spec in sorted(REGISTRY.values(), key=lambda item: item.size_bytes)
    ]


__all__ = ["build_detector", "describe_available", "DetectorError", "WeightError"]
