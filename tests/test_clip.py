"""Clip encoding, metadata and keyframe selection.

Clips are written and then read back with OpenCV, so these tests verify real
encoded video rather than the writer merely having been called.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cved.detect.base import Detection
from cved.events.clip import (
    ClipWriteError,
    build_metadata,
    decode,
    ffmpeg_binary,
    select_keyframes,
    write_event,
)
from cved.events.engine import Event, FrameRecord
from cved.overlay import encode_jpeg

WIDTH, HEIGHT, FPS = 320, 240, 10.0


def make_frame(index: int, *, objects: int = 1) -> FrameRecord:
    canvas = np.full((HEIGHT, WIDTH, 3), 30 + index, dtype=np.uint8)
    cv2.putText(canvas, str(index), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    detections = [
        Detection(
            bbox=(10.0 + slot * 40, 50.0, 60.0 + slot * 40, 180.0),
            confidence=0.8,
            class_id=0,
            class_name="person",
            track_id=slot + 1,
        )
        for slot in range(objects)
    ]
    return FrameRecord(
        frame_index=index,
        timestamp=index / FPS,
        jpeg=encode_jpeg(canvas, 85),
        detections=detections,
        triggering=objects,
    )


def make_event(frames: list[FrameRecord], **overrides: object) -> Event:
    options: dict[str, object] = {
        "event_id": "a" * 32,
        "stream_id": "stream-1",
        "stream_name": "cam-1",
        "started_at": frames[0].timestamp if frames else 0.0,
        "ended_at": frames[-1].timestamp if frames else 0.0,
        "created_at": "2026-01-01T00:00:00.000+00:00",
        "frames": frames,
        "peak_objects": max((f.triggering for f in frames), default=0),
        "trigger_prompt": "person",
        "trigger_classes": ("person",),
        "class_counts": {"person": 2},
        "tracks": [{"track_id": 1, "class_name": "person"}],
        "close_reason": "post_roll_elapsed",
        "fps": FPS,
        "frame_width": WIDTH,
        "frame_height": HEIGHT,
    }
    options.update(overrides)
    return Event(**options)  # type: ignore[arg-type]


class TestWriting:
    def test_clip_is_written_and_readable(self, tmp_path: Path) -> None:
        frames = [make_frame(index) for index in range(20)]
        artifacts = write_event(make_event(frames), tmp_path)

        assert artifacts.clip_path.is_file()
        assert artifacts.size_bytes > 0

        capture = cv2.VideoCapture(str(artifacts.clip_path))
        try:
            assert capture.isOpened()
            read = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                assert frame.shape == (HEIGHT, WIDTH, 3)
                read += 1
        finally:
            capture.release()

        assert read == len(frames)

    def test_metadata_sidecar_matches_the_clip(self, tmp_path: Path) -> None:
        frames = [make_frame(index, objects=2) for index in range(12)]
        artifacts = write_event(make_event(frames), tmp_path)

        document = json.loads(artifacts.metadata_path.read_text())
        assert document["clip_name"] == artifacts.clip_path.stem
        assert document["stream_name"] == "cam-1"
        assert document["video"]["frames_written"] == 12
        assert len(document["frames"]) == 12
        assert document["frames"][0]["objects"][0]["type"] == "person"
        assert document["event"]["close_reason"] == "post_roll_elapsed"

    def test_legacy_metadata_keys_are_retained(self, tmp_path: Path) -> None:
        """Downstream consumers read these exact keys."""
        artifacts = write_event(make_event([make_frame(index) for index in range(5)]), tmp_path)
        document = json.loads(artifacts.metadata_path.read_text())

        for key in ("clip_name", "timestamp", "stream_name", "frames"):
            assert key in document
        frame = document["frames"][0]
        assert set(frame["objects"][0]["bbox"]) == {"lX", "tY", "rX", "bY"}

    def test_no_partial_file_is_left_behind(self, tmp_path: Path) -> None:
        write_event(make_event([make_frame(i) for i in range(5)]), tmp_path)
        assert list(tmp_path.glob(".*part")) == []
        assert list(tmp_path.glob(".*.mp4")) == []

    def test_event_with_no_decodable_frames_raises(self, tmp_path: Path) -> None:
        broken = [
            FrameRecord(frame_index=i, timestamp=i / FPS, jpeg=b"not-a-jpeg") for i in range(4)
        ]
        with pytest.raises(ClipWriteError):
            write_event(make_event(broken), tmp_path)

    def test_filename_is_filesystem_safe(self, tmp_path: Path) -> None:
        artifacts = write_event(
            make_event([make_frame(i) for i in range(4)], stream_name="cam/../etc 1"),
            tmp_path,
        )
        assert artifacts.clip_path.parent == tmp_path
        assert "/" not in artifacts.clip_path.name


class TestCodec:
    @pytest.mark.skipif(ffmpeg_binary() is None, reason="ffmpeg is not installed")
    def test_clip_is_transcoded_to_browser_playable_h264(self, tmp_path: Path) -> None:
        """mp4v cannot play in a browser, which would break the clip gallery."""
        artifacts = write_event(make_event([make_frame(i) for i in range(10)]), tmp_path)
        assert artifacts.codec in {"avc1", "h264"}
        assert artifacts.browser_playable

        document = json.loads(artifacts.metadata_path.read_text())
        assert document["video"]["browser_playable"] is True

    def test_transcode_can_be_declined(self, tmp_path: Path) -> None:
        artifacts = write_event(
            make_event([make_frame(i) for i in range(6)]),
            tmp_path,
            ensure_browser_playable=False,
        )
        assert artifacts.clip_path.is_file()


class TestKeyframes:
    def test_keyframes_prefer_frames_with_more_objects(self) -> None:
        frames = [make_frame(index, objects=1) for index in range(20)]
        for index in (8, 9, 10):
            frames[index] = make_frame(index, objects=5)

        event = make_event(frames)
        chosen = select_keyframes(event, 3)
        assert len(chosen) == 3

        busy = {frames[index].jpeg for index in (8, 9, 10)}
        assert any(frame in busy for frame in chosen)

    def test_keyframe_count_is_clamped_to_available_frames(self) -> None:
        event = make_event([make_frame(index) for index in range(2)])
        assert len(select_keyframes(event, 10)) <= 2

    def test_single_keyframe_request(self) -> None:
        event = make_event([make_frame(index) for index in range(10)])
        assert len(select_keyframes(event, 1)) == 1

    def test_no_frames_yields_no_keyframes(self) -> None:
        assert select_keyframes(make_event([]), 3) == []

    def test_keyframes_are_decodable_images(self) -> None:
        event = make_event([make_frame(index) for index in range(10)])
        for jpeg in select_keyframes(event, 3):
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            assert decoded.shape == (HEIGHT, WIDTH, 3)

    def test_keyframes_are_written_alongside_the_clip(self, tmp_path: Path) -> None:
        artifacts = write_event(
            make_event([make_frame(i) for i in range(10)]), tmp_path, keyframe_count=3
        )
        assert len(artifacts.keyframes) == 3


def test_decode_returns_none_for_corrupt_frame() -> None:
    record = FrameRecord(frame_index=0, timestamp=0.0, jpeg=b"\x00\x01\x02")
    assert decode(record) is None


def test_build_metadata_without_writing(tmp_path: Path) -> None:
    event = make_event([make_frame(index) for index in range(3)])
    document = build_metadata(event, tmp_path / "clip.mp4")
    assert document["event_id"] == event.event_id
    assert document["video"]["fps"] == pytest.approx(FPS)
