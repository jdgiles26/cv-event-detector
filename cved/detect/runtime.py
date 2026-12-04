"""ONNX Runtime session construction and hardware provider selection."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .base import DetectorError

logger = logging.getLogger(__name__)

# Highest-performing provider first. Only providers the installed onnxruntime
# build actually reports are used, so the same code path runs on Apple Silicon
# (CoreML), NVIDIA hosts (CUDA/TensorRT) and CPU-only cloud VMs.
_PREFERRED_PROVIDERS: tuple[str, ...] = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "ROCMExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)


def select_providers(explicit: Sequence[str] | None = None) -> list[str]:
    """Return the ONNX Runtime providers to use, best-first.

    ``explicit`` is filtered against what is actually available so a stale
    ``CVED_DETECTOR_PROVIDERS`` value degrades instead of failing the process.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise DetectorError(
            "onnxruntime is not installed. Install it with "
            "'pip install onnxruntime' (or 'onnxruntime-gpu' on NVIDIA hosts)."
        ) from exc

    available = list(ort.get_available_providers())
    if explicit:
        chosen = [name for name in explicit if name in available]
        missing = [name for name in explicit if name not in available]
        if missing:
            logger.warning(
                "Requested ONNX providers unavailable in this build and skipped: %s. Available: %s",
                ", ".join(missing),
                ", ".join(available),
            )
        if chosen:
            return chosen
        logger.warning("No requested provider is available; falling back to auto-selection.")

    ordered = [name for name in _PREFERRED_PROVIDERS if name in available]
    if not ordered:
        # An unusual build; use whatever it offers rather than refusing to start.
        ordered = available
    if not ordered:
        raise DetectorError("onnxruntime reports no execution providers.")
    return ordered


def create_session(
    model_path: Path,
    *,
    providers: Sequence[str] | None = None,
    intra_threads: int = 0,
):
    """Build an inference session, logging the provider actually bound."""
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise DetectorError("onnxruntime is not installed.") from exc

    if not model_path.is_file():
        raise DetectorError(f"Model file not found: {model_path}")

    resolved = select_providers(providers)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    if intra_threads > 0:
        options.intra_op_num_threads = intra_threads

    try:
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=resolved)
    except Exception as exc:  # onnxruntime raises bare Exception subclasses
        raise DetectorError(f"Failed to load {model_path}: {exc}") from exc

    logger.info(
        "ONNX session ready: %s via %s",
        model_path.name,
        ", ".join(session.get_providers()),
    )
    return session


def graph_input_size(session, fallback: tuple[int, int]) -> tuple[int, int]:
    """Read ``(height, width)`` from the graph, tolerating dynamic axes."""
    shape = session.get_inputs()[0].shape
    if len(shape) != 4:
        return fallback
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or height <= 0:
        height = fallback[0]
    if not isinstance(width, int) or width <= 0:
        width = fallback[1]
    return int(height), int(width)


def nms_per_class(
    boxes_xywh: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    score_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[int]:
    """Class-aware non-maximum suppression.

    Returns indices into the input arrays, highest score first. Suppression is
    per class so an overlapping ``person`` and ``bicycle`` both survive.
    """
    import cv2

    if boxes_xywh.size == 0:
        return []

    keep: list[int] = []
    for class_id in np.unique(class_ids):
        mask = np.flatnonzero(class_ids == class_id)
        picked = cv2.dnn.NMSBoxes(
            boxes_xywh[mask].tolist(),
            scores[mask].astype(float).tolist(),
            score_threshold,
            iou_threshold,
        )
        if len(picked) == 0:
            continue
        keep.extend(int(mask[index]) for index in np.asarray(picked).flatten())

    keep.sort(key=lambda index: float(scores[index]), reverse=True)
    return keep[:max_detections]
