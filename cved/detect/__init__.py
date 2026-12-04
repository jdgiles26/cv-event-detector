"""Pluggable object-detection backends.

All backends are real ONNX Runtime graphs. Nothing in this package falls back to
a heuristic or placeholder detector: if a model cannot be loaded the error
surfaces so the operator knows detection is unavailable.
"""

from __future__ import annotations

from .base import COCO_CLASSES, Detection, Detector, DetectorError
from .prompts import DEFAULT_PROMPT, PromptResolution, resolve_prompt
from .registry import build_detector, describe_available
from .weights import REGISTRY, WeightError, WeightSpec, available_weights, resolve_weights
from .yolo import UltralyticsYoloDetector
from .yolox import YoloxDetector

__all__ = [
    "COCO_CLASSES",
    "DEFAULT_PROMPT",
    "REGISTRY",
    "Detection",
    "Detector",
    "DetectorError",
    "PromptResolution",
    "UltralyticsYoloDetector",
    "WeightError",
    "WeightSpec",
    "YoloxDetector",
    "available_weights",
    "build_detector",
    "describe_available",
    "resolve_prompt",
    "resolve_weights",
]
