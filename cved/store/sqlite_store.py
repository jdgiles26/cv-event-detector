"""SQLite-backed event store.

Events previously existed only as loose files in an output directory, so there
was no way to ask "what happened on camera 3 in the last hour" or "which events
did the reviewer reject" without walking the filesystem and parsing every JSON
sidecar. This store keeps the queryable record while the clip and metadata stay
on disk where other tools can still read them.

SQLite is used in WAL mode, which allows concurrent readers (the API) alongside
one writer (the stream worker) and survives process restarts. It needs no
service, so the same code runs on a laptop and on a single cloud VM.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


class ReviewStatus(str, Enum):
    """Adjudication state of an event."""

    DISABLED = "disabled"
    PENDING = "pending"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    event_id         TEXT PRIMARY KEY,
    stream_id        TEXT NOT NULL,
    stream_name      TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL,
    started_at       REAL NOT NULL DEFAULT 0,
    ended_at         REAL NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0,
    peak_objects     INTEGER NOT NULL DEFAULT 0,
    frame_count      INTEGER NOT NULL DEFAULT 0,
    trigger_prompt   TEXT NOT NULL DEFAULT '',
    class_counts     TEXT NOT NULL DEFAULT '{}',
    tracks           TEXT NOT NULL DEFAULT '[]',
    close_reason     TEXT NOT NULL DEFAULT '',
    fps              REAL NOT NULL DEFAULT 0,
    width            INTEGER NOT NULL DEFAULT 0,
    height           INTEGER NOT NULL DEFAULT 0,
    clip_path        TEXT,
    metadata_path    TEXT,
    keyframe_paths   TEXT NOT NULL DEFAULT '[]',
    codec            TEXT NOT NULL DEFAULT '',
    size_bytes       INTEGER NOT NULL DEFAULT 0,
    browser_playable INTEGER NOT NULL DEFAULT 0,
    review_status    TEXT NOT NULL DEFAULT 'disabled',
    review_verdict   TEXT,
    review_model     TEXT,
    review_latency_ms INTEGER,
    reviewed_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_created  ON events (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_stream   ON events (stream_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_review   ON events (review_status, created_at DESC);
"""


@dataclass(slots=True)
class EventRecord:
    """A stored event as returned by queries."""

    event_id: str
    stream_id: str
    stream_name: str
    created_at: str
    started_at: float
    ended_at: float
    duration_seconds: float
    peak_objects: int
    frame_count: int
    trigger_prompt: str
    class_counts: dict[str, int]
    tracks: list[dict[str, Any]]
    close_reason: str
    fps: float
    width: int
    height: int
    clip_path: str | None
    metadata_path: str | None
    keyframe_paths: list[str] = field(default_factory=list)
    codec: str = ""
    size_bytes: int = 0
    browser_playable: bool = False
    review_status: str = ReviewStatus.DISABLED.value
    review_verdict: dict[str, Any] | None = None
    review_model: str | None = None
    review_latency_ms: int | None = None
    reviewed_at: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> EventRecord:
        return cls(
            event_id=row["event_id"],
            stream_id=row["stream_id"],
            stream_name=row["stream_name"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            duration_seconds=row["duration_seconds"],
            peak_objects=row["peak_objects"],
            frame_count=row["frame_count"],
            trigger_prompt=row["trigger_prompt"],
            class_counts=_loads(row["class_counts"], {}),
            tracks=_loads(row["tracks"], []),
            close_reason=row["close_reason"],
            fps=row["fps"],
            width=row["width"],
            height=row["height"],
            clip_path=row["clip_path"],
            metadata_path=row["metadata_path"],
            keyframe_paths=_loads(row["keyframe_paths"], []),
            codec=row["codec"],
            size_bytes=row["size_bytes"],
            browser_playable=bool(row["browser_playable"]),
            review_status=row["review_status"],
            review_verdict=_loads(row["review_verdict"], None),
            review_model=row["review_model"],
            review_latency_ms=row["review_latency_ms"],
            reviewed_at=row["reviewed_at"],
        )

    def to_payload(self) -> dict[str, Any]:
        """JSON-serialisable form for the API and the operator console."""
        return {
            "event_id": self.event_id,
            "stream_id": self.stream_id,
            "stream_name": self.stream_name,
            "created_at": self.created_at,
            "started_at": round(self.started_at, 3),
            "ended_at": round(self.ended_at, 3),
            "duration_seconds": round(self.duration_seconds, 3),
            "peak_objects": self.peak_objects,
            "frame_count": self.frame_count,
            "trigger_prompt": self.trigger_prompt,
            "class_counts": self.class_counts,
            "tracks": self.tracks,
            "close_reason": self.close_reason,
            "video": {
                "fps": round(self.fps, 3),
                "width": self.width,
                "height": self.height,
                "codec": self.codec,
                "size_bytes": self.size_bytes,
                "browser_playable": self.browser_playable,
            },
            "clip_url": f"/api/events/{self.event_id}/clip" if self.clip_path else None,
            "keyframe_urls": [
                f"/api/events/{self.event_id}/keyframe/{index}"
                for index in range(len(self.keyframe_paths))
            ],
            "review": {
                "status": self.review_status,
                "verdict": self.review_verdict,
                "model": self.review_model,
                "latency_ms": self.review_latency_ms,
                "reviewed_at": self.reviewed_at,
            },
        }


def _loads(raw: Any, default: Any) -> Any:
    if raw in (None, ""):
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


class EventStore:
    """Thread-safe SQLite event store."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._connection.row_factory = sqlite3.Row
        self._initialise()

    # ------------------------------------------------------------------ set-up
    def _initialise(self) -> None:
        with self._lock:
            cursor = self._connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.executescript(_SCHEMA)
            cursor.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                ("version", str(_SCHEMA_VERSION)),
            )
            self._connection.commit()
        logger.info("Event store ready at %s", self.path)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> EventStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ writes
    def insert_event(
        self,
        event: Any,
        *,
        clip_path: Path | None = None,
        metadata_path: Path | None = None,
        keyframe_paths: Sequence[Path] = (),
        codec: str = "",
        size_bytes: int = 0,
        browser_playable: bool = False,
        review_status: ReviewStatus | str = ReviewStatus.DISABLED,
    ) -> str:
        """Persist a closed event. Returns its id."""
        status = (
            review_status.value if isinstance(review_status, ReviewStatus) else str(review_status)
        )
        with self._lock:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, stream_id, stream_name, created_at, started_at,
                    ended_at, duration_seconds, peak_objects, frame_count,
                    trigger_prompt, class_counts, tracks, close_reason, fps,
                    width, height, clip_path, metadata_path, keyframe_paths,
                    codec, size_bytes, browser_playable, review_status
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    event.event_id,
                    event.stream_id,
                    event.stream_name,
                    event.created_at,
                    float(event.started_at),
                    float(event.ended_at),
                    float(event.duration),
                    int(event.peak_objects),
                    int(event.frame_count),
                    event.trigger_prompt,
                    json.dumps(event.class_counts),
                    json.dumps(event.tracks),
                    event.close_reason,
                    float(event.fps),
                    int(event.frame_width),
                    int(event.frame_height),
                    str(clip_path) if clip_path else None,
                    str(metadata_path) if metadata_path else None,
                    json.dumps([str(path) for path in keyframe_paths]),
                    codec,
                    int(size_bytes),
                    1 if browser_playable else 0,
                    status,
                ),
            )
            self._connection.commit()
        return event.event_id

    def set_review(
        self,
        event_id: str,
        *,
        status: ReviewStatus | str,
        verdict: dict[str, Any] | None = None,
        model: str | None = None,
        latency_ms: int | None = None,
    ) -> bool:
        """Record the outcome of a review. Returns whether a row was updated."""
        value = status.value if isinstance(status, ReviewStatus) else str(status)
        with self._lock:
            cursor = self._connection.execute(
                """
                UPDATE events
                   SET review_status = ?, review_verdict = ?, review_model = ?,
                       review_latency_ms = ?, reviewed_at = ?
                 WHERE event_id = ?
                """,
                (
                    value,
                    json.dumps(verdict) if verdict is not None else None,
                    model,
                    latency_ms,
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    event_id,
                ),
            )
            self._connection.commit()
            return cursor.rowcount > 0

    def delete(self, event_id: str) -> bool:
        with self._lock:
            cursor = self._connection.execute("DELETE FROM events WHERE event_id = ?", (event_id,))
            self._connection.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------- reads
    def get(self, event_id: str) -> EventRecord | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return EventRecord.from_row(row) if row else None

    def query(
        self,
        *,
        stream_id: str | None = None,
        review_status: str | None = None,
        class_name: str | None = None,
        since: str | None = None,
        until: str | None = None,
        min_objects: int | None = None,
        limit: int = 50,
        offset: int = 0,
        order: str = "desc",
    ) -> tuple[list[EventRecord], int]:
        """Filtered, paginated event query. Returns the page and total count."""
        clauses: list[str] = []
        params: list[Any] = []

        if stream_id:
            clauses.append("stream_id = ?")
            params.append(stream_id)
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        if until:
            clauses.append("created_at <= ?")
            params.append(until)
        if min_objects is not None:
            clauses.append("peak_objects >= ?")
            params.append(int(min_objects))
        if class_name:
            # class_counts is a JSON object keyed by class name. Matching the key
            # through json_each keeps the name a bound parameter: splicing it into
            # a JSON path instead made '$.' || 'traffic.light' mean the nested key
            # light inside traffic (so an exact key never matched), and on SQLite
            # before 3.38 an unbalanced quote in the name raised rather than
            # returning NULL, turning a plain GET into a 500.
            clauses.append("EXISTS (SELECT 1 FROM json_each(events.class_counts) WHERE key = ?)")
            params.append(class_name)

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        direction = "ASC" if str(order).lower() == "asc" else "DESC"
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))

        with self._lock:
            total = self._connection.execute(
                f"SELECT COUNT(*) AS n FROM events{where}", params
            ).fetchone()["n"]
            rows = self._connection.execute(
                f"SELECT * FROM events{where} ORDER BY created_at {direction} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        return [EventRecord.from_row(row) for row in rows], int(total)

    def statistics(self) -> dict[str, Any]:
        """Aggregate counts for the console header and ``/health``."""
        with self._lock:
            totals = self._connection.execute(
                """
                SELECT COUNT(*)                  AS events,
                       COALESCE(SUM(size_bytes), 0) AS bytes,
                       COALESCE(AVG(duration_seconds), 0) AS avg_duration,
                       COALESCE(MAX(created_at), '')      AS latest
                  FROM events
                """
            ).fetchone()
            by_status = self._connection.execute(
                "SELECT review_status AS status, COUNT(*) AS n FROM events GROUP BY review_status"
            ).fetchall()
            by_stream = self._connection.execute(
                "SELECT stream_name AS name, COUNT(*) AS n "
                "FROM events GROUP BY stream_name ORDER BY n DESC LIMIT 20"
            ).fetchall()

        return {
            "events": int(totals["events"]),
            "clip_bytes": int(totals["bytes"]),
            "avg_duration_seconds": round(float(totals["avg_duration"]), 3),
            "latest_event_at": totals["latest"] or None,
            "by_review_status": {row["status"]: int(row["n"]) for row in by_status},
            "by_stream": {row["name"]: int(row["n"]) for row in by_stream},
        }

    def healthy(self) -> bool:
        """Whether the store can actually be written to right now.

        ``/ready`` used to check that ``output_dir`` existed, which proved
        neither that the database was where the configuration said nor that its
        directory was writable. This writes a single row to a dedicated table
        and keeps it, so the probe exercises the real file on the real
        filesystem without touching event data or growing without bound.
        """
        try:
            with self._lock:
                self._connection.execute(
                    "CREATE TABLE IF NOT EXISTS store_health ("
                    "  id INTEGER PRIMARY KEY CHECK (id = 1), checked_at REAL NOT NULL)"
                )
                self._connection.execute(
                    "INSERT INTO store_health (id, checked_at) VALUES (1, ?) "
                    "ON CONFLICT(id) DO UPDATE SET checked_at = excluded.checked_at",
                    (time.time(),),
                )
                self._connection.commit()
            return True
        except sqlite3.Error as exc:
            logger.warning("Event store is not writable: %s", exc)
            return False

    def pending_reviews(self, limit: int = 20) -> list[EventRecord]:
        records, _ = self.query(review_status=ReviewStatus.PENDING.value, limit=limit, order="asc")
        return records

    def prune(self, *, keep: int) -> int:
        """Delete all but the newest ``keep`` events. Returns rows removed."""
        keep = max(0, int(keep))
        with self._lock:
            cursor = self._connection.execute(
                """
                DELETE FROM events WHERE event_id IN (
                    SELECT event_id FROM events
                    ORDER BY created_at DESC LIMIT -1 OFFSET ?
                )
                """,
                (keep,),
            )
            self._connection.commit()
            return cursor.rowcount

    def iter_clip_paths(self) -> Iterable[Path]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT clip_path FROM events WHERE clip_path IS NOT NULL"
            ).fetchall()
        for row in rows:
            yield Path(row["clip_path"])

    def referenced_paths(self) -> set[Path]:
        """Every clip, metadata and keyframe path a stored event points at.

        Deliberately narrow. Retention needs the paths and nothing else, and
        assembling them by paging ``query()`` cost a ``COUNT(*)`` scan per page
        plus a full ``EventRecord`` deserialization per row -- quadratic on
        exactly the oversized databases retention exists to reclaim. Measured
        on 20k events: 0.96 s per snapshot that way, and retention takes two
        snapshots; this is one pass over three columns.
        """
        with self._lock:
            rows = self._connection.execute(
                "SELECT clip_path, metadata_path, keyframe_paths FROM events"
            ).fetchall()

        paths: set[Path] = set()
        for row in rows:
            for column in ("clip_path", "metadata_path"):
                value = row[column]
                if value:
                    paths.add(Path(value))
            for frame in _loads(row["keyframe_paths"], []) or []:
                if frame:
                    paths.add(Path(str(frame)))
        return paths
