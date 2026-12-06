"""Class-aware IoU tracker with confirmation and dwell accounting.

Improvements over the tracker this replaces:

* **Class-aware association** — a ``person`` track can no longer absorb a
  ``car`` detection, which previously produced identity swaps whenever objects
  of different classes overlapped.
* **Confirmation gating** — tracks stay ``TENTATIVE`` until seen
  ``min_hits`` times, so a single-frame false positive never raises an event.
* **Age in frames, not wall-clock** — survives slow inference on CPU hosts
  without dropping every track between frames.
* **Dwell and displacement** — first/last seen timestamps and centroid history
  feed the zone-dwell event rules and are written into clip metadata.
* **Vectorised, deterministic association** — one NumPy IoU matrix and a sorted
  greedy pass, replacing a mutating ``while True`` loop whose result depended on
  array scan order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..detect.base import Detection


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


@dataclass(slots=True)
class Track:
    """State for one tracked object."""

    track_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    first_frame: int
    last_frame: int
    first_timestamp: float
    last_timestamp: float
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    state: TrackState = TrackState.TENTATIVE
    centroids: list[tuple[float, float]] = field(default_factory=list)

    @property
    def centroid(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0,
        )

    @property
    def dwell_seconds(self) -> float:
        """Seconds between the first and most recent observation."""
        return max(0.0, self.last_timestamp - self.first_timestamp)

    @property
    def displacement(self) -> float:
        """Euclidean distance between the first and latest centroid."""
        if len(self.centroids) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.centroids[0], self.centroids[-1]
        return float(np.hypot(x1 - x0, y1 - y0))

    def to_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "state": self.state.value,
            "hits": self.hits,
            "dwell_seconds": round(self.dwell_seconds, 3),
            "displacement_px": round(self.displacement, 1),
            "confidence": round(self.confidence, 4),
        }


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two ``(N, 4)`` / ``(M, 4)`` xyxy box arrays."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    intersection = wh[..., 0] * wh[..., 1]

    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(union > 0, intersection / union, 0.0)
    return result.astype(np.float32)


class IouTracker:
    """Greedy IoU tracker producing stable, class-consistent track ids."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        max_age: int = 15,
        min_hits: int = 2,
        max_centroid_history: int = 240,
        class_aware: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_centroid_history = max_centroid_history
        self.class_aware = class_aware

        self._tracks: list[Track] = []
        self._next_id = 1
        self._frame = 0

    # ------------------------------------------------------------------ public
    @property
    def tracks(self) -> Sequence[Track]:
        return tuple(self._tracks)

    @property
    def confirmed_tracks(self) -> tuple[Track, ...]:
        return tuple(t for t in self._tracks if t.state is TrackState.CONFIRMED)

    def update(self, detections: Sequence[Detection], *, timestamp: float = 0.0) -> list[Detection]:
        """Associate ``detections`` with existing tracks, assigning track ids.

        Detections are mutated in place with their ``track_id`` and returned so
        the call site can keep using the same list.
        """
        self._frame += 1
        for track in self._tracks:
            track.age += 1
            track.time_since_update += 1

        if detections:
            det_boxes = np.asarray([d.bbox for d in detections], dtype=np.float32)
            det_classes = np.asarray([d.class_id for d in detections], dtype=np.int32)
        else:
            det_boxes = np.zeros((0, 4), dtype=np.float32)
            det_classes = np.zeros((0,), dtype=np.int32)

        if self._tracks:
            trk_boxes = np.asarray([t.bbox for t in self._tracks], dtype=np.float32)
            trk_classes = np.asarray([t.class_id for t in self._tracks], dtype=np.int32)
        else:
            trk_boxes = np.zeros((0, 4), dtype=np.float32)
            trk_classes = np.zeros((0,), dtype=np.int32)

        matches = self._associate(det_boxes, det_classes, trk_boxes, trk_classes)

        matched_dets: set[int] = set()
        for det_index, trk_index in matches:
            detection = detections[det_index]
            track = self._tracks[trk_index]
            track.bbox = detection.bbox
            track.confidence = detection.confidence
            track.hits += 1
            track.time_since_update = 0
            track.last_frame = self._frame
            track.last_timestamp = timestamp
            track.centroids.append(detection.centroid)
            if len(track.centroids) > self.max_centroid_history:
                del track.centroids[: len(track.centroids) - self.max_centroid_history]
            if track.state is TrackState.TENTATIVE and track.hits >= self.min_hits:
                track.state = TrackState.CONFIRMED
            detection.track_id = track.track_id
            matched_dets.add(det_index)

        for det_index, detection in enumerate(detections):
            if det_index in matched_dets:
                continue
            track = Track(
                track_id=self._next_id,
                class_id=detection.class_id,
                class_name=detection.class_name,
                bbox=detection.bbox,
                confidence=detection.confidence,
                first_frame=self._frame,
                last_frame=self._frame,
                first_timestamp=timestamp,
                last_timestamp=timestamp,
                centroids=[detection.centroid],
            )
            if self.min_hits <= 1:
                track.state = TrackState.CONFIRMED
            self._tracks.append(track)
            detection.track_id = track.track_id
            self._next_id += 1

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]
        return list(detections)

    def reset(self) -> None:
        self._tracks.clear()
        self._frame = 0

    # ----------------------------------------------------------------- private
    def _associate(
        self,
        det_boxes: np.ndarray,
        det_classes: np.ndarray,
        trk_boxes: np.ndarray,
        trk_classes: np.ndarray,
    ) -> list[tuple[int, int]]:
        """Greedy highest-IoU-first matching, optionally gated by class."""
        if det_boxes.size == 0 or trk_boxes.size == 0:
            return []

        scores = iou_matrix(det_boxes, trk_boxes)
        if self.class_aware:
            compatible = det_classes[:, None] == trk_classes[None, :]
            scores = np.where(compatible, scores, 0.0)

        candidates = np.argwhere(scores >= self.iou_threshold)
        if candidates.size == 0:
            return []

        # Sort by IoU descending; ties broken by index for determinism.
        order = sorted(
            (tuple(pair) for pair in candidates),
            key=lambda pair: (-float(scores[pair[0], pair[1]]), pair[0], pair[1]),
        )

        used_dets: set[int] = set()
        used_trks: set[int] = set()
        matches: list[tuple[int, int]] = []
        for det_index, trk_index in order:
            if det_index in used_dets or trk_index in used_trks:
                continue
            used_dets.add(det_index)
            used_trks.add(trk_index)
            matches.append((int(det_index), int(trk_index)))
        return matches


def count_by_class(detections: Iterable[Detection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in detections:
        counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
    return counts
