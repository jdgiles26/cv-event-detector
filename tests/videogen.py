"""Deterministic test video generation.

Builds real H.264/MPEG-4 files whose frames contain genuine photographic
objects, so the detector under test does actual recognition rather than being
handed synthetic shapes it was never trained on. Crops are taken from the
cached reference photograph at coordinates verified against the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import DOG_BOX, reference_image


@dataclass(slots=True)
class GeneratedVideo:
    """A written test video and the ground truth used to build it."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    object_frames: tuple[int, int]
    objects_per_frame: int
    class_name: str

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps


def _crop(box: tuple[int, int, int, int], scale: float) -> np.ndarray:
    image = cv2.imread(str(reference_image()))
    if image is None:  # pragma: no cover - cache corruption
        raise RuntimeError("reference image could not be decoded")
    x1, y1, x2, y2 = box
    patch = image[y1:y2, x1:x2].copy()
    if scale != 1.0:
        patch = cv2.resize(
            patch,
            (max(1, int(patch.shape[1] * scale)), max(1, int(patch.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return patch


def make_event_video(
    path: Path,
    *,
    width: int = 854,
    height: int = 480,
    fps: float = 10.0,
    frame_count: int = 60,
    object_frames: tuple[int, int] = (15, 40),
    objects_per_frame: int = 2,
    scale: float = 0.85,
) -> GeneratedVideo:
    """Write a video with real objects present only during ``object_frames``.

    The quiet frames before and after let the event engine's pre-roll, trigger
    and post-roll logic all be exercised against genuine detections.
    """
    patch = _crop(DOG_BOX, scale)
    patch_h, patch_w = patch.shape[:2]

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():  # pragma: no cover - no encoder available
        raise RuntimeError(f"could not open a video writer for {path}")

    start, end = object_frames
    try:
        for index in range(frame_count):
            frame = np.full((height, width), 78, dtype=np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            # A textured floor band keeps the scene from being a flat colour.
            cv2.rectangle(frame, (0, int(height * 0.78)), (width, height), (62, 66, 70), -1)

            if start <= index <= end:
                drift = int((index - start) * 1.5)
                for slot in range(objects_per_frame):
                    x = 40 + slot * (patch_w + 90) + drift
                    y = max(0, height - patch_h - 24)
                    if x + patch_w > width or y + patch_h > height:
                        continue
                    frame[y : y + patch_h, x : x + patch_w] = patch
            writer.write(frame)
    finally:
        writer.release()

    if not path.is_file() or path.stat().st_size == 0:  # pragma: no cover
        raise RuntimeError(f"video generation produced no output at {path}")

    return GeneratedVideo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        object_frames=object_frames,
        objects_per_frame=objects_per_frame,
        class_name="dog",
    )


def make_empty_video(
    path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 10.0,
    frame_count: int = 20,
) -> GeneratedVideo:
    """Write a video containing nothing a COCO detector should recognise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():  # pragma: no cover
        raise RuntimeError(f"could not open a video writer for {path}")
    try:
        for index in range(frame_count):
            value = 40 + (index % 12)
            writer.write(np.full((height, width, 3), value, dtype=np.uint8))
    finally:
        writer.release()

    return GeneratedVideo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        object_frames=(-1, -1),
        objects_per_frame=0,
        class_name="",
    )
