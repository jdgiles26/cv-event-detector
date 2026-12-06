"""Event retention.

``EventStore.prune`` deletes rows; on its own that leaves the clip and keyframe
files behind as orphans, because the only record of where they lived was the row
that was just removed. This module does both halves in the right order — read
the file paths first, then delete the rows, then unlink what is no longer
referenced — and is the single place the service calls to enforce
``CVED_EVENT_RETENTION``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .sqlite_store import EventStore

logger = logging.getLogger(__name__)


def apply_retention(store: EventStore, *, keep: int) -> int:
    """Keep the newest ``keep`` events, deleting older rows and their files.

    ``keep <= 0`` means unlimited and does nothing. Returns the number of rows
    removed. A file that cannot be unlinked is logged and skipped: losing a
    clip is not a reason to abort retention and let the database grow.
    """
    keep = int(keep)
    if keep <= 0:
        return 0

    # The paths have to be collected while the rows still exist. Anything
    # referenced after the delete is still live and must be left alone.
    before = _referenced_files(store)
    removed = store.prune(keep=keep)
    if removed <= 0:
        return 0

    still_referenced = _referenced_files(store)
    orphaned = before - still_referenced

    unlinked = 0
    for path in orphaned:
        try:
            path.unlink()
            unlinked += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("Could not remove %s during retention: %s", path, exc)

    logger.info(
        "Retention: removed %d event(s) beyond the newest %d, unlinked %d file(s)",
        removed,
        keep,
        unlinked,
    )
    return removed


def _referenced_files(store: EventStore) -> set[Path]:
    """Every clip, keyframe and metadata file any surviving event points at."""
    files: set[Path] = set()
    # query() caps at 500 rows per call, so page until the table is exhausted.
    offset = 0
    while True:
        records, total = store.query(limit=500, offset=offset)
        if not records:
            break
        for record in records:
            if record.clip_path:
                files.add(Path(record.clip_path))
            if record.metadata_path:
                files.add(Path(record.metadata_path))
            files.update(Path(frame) for frame in record.keyframe_paths)
        offset += len(records)
        if offset >= total:
            break
    return files
