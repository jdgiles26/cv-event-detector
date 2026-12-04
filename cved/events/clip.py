"""Clip and metadata writing for closed events."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .engine import Event, FrameRecord

logger = logging.getLogger(__name__)

# avc1/H.264 is the broadly playable choice but is not present in every OpenCV
# build (notably the headless wheels), so mp4v is the fallback.
_FOURCC_CANDIDATES = ("avc1", "mp4v")

# Codecs an ordinary <video> element can play. mp4v (MPEG-4 Part 2) cannot be
# decoded by Chrome, Safari or Firefox, so a clip written with it is transcoded
# when ffmpeg is present; otherwise the operator console falls back to showing
# the event's keyframes instead of a dead player.
_BROWSER_CODECS = frozenset({"avc1", "h264"})

_TRANSCODE_TIMEOUT = 120

# Probing an unavailable fourcc makes the FFmpeg backend log loudly, so the
# result is cached and the noise happens at most once per process.
_working_codec: str | None = None


class ClipWriteError(RuntimeError):
    """Raised when no usable video encoder could produce the clip."""


@dataclass(slots=True)
class ClipArtifacts:
    """Files and keyframes produced for one event."""

    clip_path: Path
    metadata_path: Path
    keyframes: list[bytes]
    codec: str
    size_bytes: int

    @property
    def browser_playable(self) -> bool:
        """Whether a plain HTML ``<video>`` element can play this clip."""
        return self.codec in _BROWSER_CODECS

    def to_payload(self) -> dict[str, object]:
        return {
            "clip": str(self.clip_path),
            "metadata": str(self.metadata_path),
            "codec": self.codec,
            "size_bytes": self.size_bytes,
            "keyframe_count": len(self.keyframes),
            "browser_playable": self.browser_playable,
        }


def decode(record: FrameRecord) -> np.ndarray | None:
    """Decode one buffered JPEG frame back to BGR."""
    buffer = np.frombuffer(record.jpeg, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        logger.warning("Dropping undecodable frame %d", record.frame_index)
    return frame


def select_keyframes(event: Event, count: int) -> list[bytes]:
    """Pick the most informative frames for VLM review.

    Frames are ranked by how many objects triggered on them, then spread across
    the event's duration so the sample is not clustered on one moment.
    """
    if not event.frames:
        return []
    count = max(1, min(count, len(event.frames)))

    ranked = sorted(
        event.frames,
        key=lambda record: (-record.triggering, record.frame_index),
    )
    best = ranked[: max(count * 3, count)]
    best.sort(key=lambda record: record.frame_index)

    if len(best) <= count:
        return [record.jpeg for record in best]

    step = (len(best) - 1) / (count - 1) if count > 1 else 0
    picked = [best[min(len(best) - 1, int(round(index * step)))] for index in range(count)]

    seen: set[int] = set()
    unique: list[bytes] = []
    for record in picked:
        if record.frame_index in seen:
            continue
        seen.add(record.frame_index)
        unique.append(record.jpeg)
    return unique


def build_metadata(event: Event, clip_path: Path) -> dict[str, object]:
    """Metadata document, a superset of the original on-disk schema."""
    return {
        "clip_name": clip_path.stem,
        "timestamp": event.created_at,
        "stream_name": event.stream_name,
        "stream_id": event.stream_id,
        "event_id": event.event_id,
        "event": {
            "started_at": round(event.started_at, 3),
            "ended_at": round(event.ended_at, 3),
            "duration_seconds": round(event.duration, 3),
            "peak_objects": event.peak_objects,
            "close_reason": event.close_reason,
            "trigger_prompt": event.trigger_prompt,
            "trigger_classes": list(event.trigger_classes),
            "class_counts": event.class_counts,
        },
        "video": {
            "fps": round(event.fps, 3),
            "width": event.frame_width,
            "height": event.frame_height,
            "frame_count": event.frame_count,
        },
        "tracks": event.tracks,
        "frames": [
            {
                "frame_number": record.frame_index,
                "timestamp": round(record.timestamp, 3),
                "triggering_objects": record.triggering,
                "objects": [detection.to_dict() for detection in record.detections],
            }
            for record in event.frames
        ],
    }


@lru_cache(maxsize=1)
def ffmpeg_binary() -> str | None:
    """Path to the ffmpeg CLI, if one is installed."""
    return shutil.which("ffmpeg")


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Open a VideoWriter, trying each codec until one initialises."""
    global _working_codec

    candidates = (
        (_working_codec,) + tuple(c for c in _FOURCC_CANDIDATES if c != _working_codec)
        if _working_codec
        else _FOURCC_CANDIDATES
    )
    for codec in candidates:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), max(1.0, fps), size)
        if writer.isOpened():
            _working_codec = codec
            return writer, codec
        writer.release()
    raise ClipWriteError(
        f"No usable video encoder for {path.name}. Tried: {', '.join(_FOURCC_CANDIDATES)}."
    )


def transcode_to_h264(path: Path) -> bool:
    """Transcode ``path`` to H.264 in place so browsers can play it.

    Returns ``True`` on success. A missing ffmpeg or a failed transcode is not
    an error: the clip stays valid and the console shows keyframes instead.
    """
    binary = ffmpeg_binary()
    if binary is None:
        return False

    target = path.with_suffix(".h264.mp4")
    command = [
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=_TRANSCODE_TIMEOUT, check=False
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("H.264 transcode of %s failed: %s", path.name, exc)
        target.unlink(missing_ok=True)
        return False

    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        logger.warning(
            "H.264 transcode of %s failed (exit %d): %s",
            path.name,
            result.returncode,
            (result.stderr or "").strip()[:300],
        )
        target.unlink(missing_ok=True)
        return False

    target.replace(path)
    return True


def write_event(
    event: Event,
    output_dir: Path,
    *,
    keyframe_count: int = 3,
    ensure_browser_playable: bool = True,
) -> ClipArtifacts:
    """Write the event's clip and metadata, returning their paths.

    The clip is written to a temporary name and moved into place so a consumer
    watching the output directory never observes a partially written mp4.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stream = (
        "".join(char if char.isalnum() or char in "-_" else "_" for char in event.stream_name)
        or "stream"
    )
    stem = f"{safe_stream}_{event.created_at.replace(':', '-')}_{event.event_id[:8]}"
    clip_path = output_dir / f"{stem}.mp4"
    metadata_path = output_dir / f"{stem}.json"

    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(output_dir), prefix=f".{stem}.", suffix=".mp4")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    written = 0
    try:
        writer, codec = _open_writer(tmp_path, event.fps, (event.frame_width, event.frame_height))
        try:
            for record in event.frames:
                frame = decode(record)
                if frame is None:
                    continue
                if frame.shape[1] != event.frame_width or frame.shape[0] != event.frame_height:
                    frame = cv2.resize(
                        frame,
                        (event.frame_width, event.frame_height),
                        interpolation=cv2.INTER_AREA,
                    )
                writer.write(frame)
                written += 1
        finally:
            writer.release()

        if written == 0:
            raise ClipWriteError(f"Event {event.event_id} produced no decodable frames")

        tmp_path.replace(clip_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if ensure_browser_playable and codec not in _BROWSER_CODECS:
        if transcode_to_h264(clip_path):
            codec = "h264"
        else:
            logger.info(
                "Clip %s remains %s; install ffmpeg for in-browser playback.",
                clip_path.name,
                codec,
            )

    metadata = build_metadata(event, clip_path)
    metadata["video"]["frames_written"] = written
    metadata["video"]["codec"] = codec
    metadata["video"]["browser_playable"] = codec in _BROWSER_CODECS
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    artifacts = ClipArtifacts(
        clip_path=clip_path,
        metadata_path=metadata_path,
        keyframes=select_keyframes(event, keyframe_count),
        codec=codec,
        size_bytes=clip_path.stat().st_size,
    )
    logger.info(
        "Wrote clip %s (%d frames, %.1f KB, %s)",
        clip_path.name,
        written,
        artifacts.size_bytes / 1024,
        codec,
    )
    return artifacts
