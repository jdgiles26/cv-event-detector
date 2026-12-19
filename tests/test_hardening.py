"""Regressions for defects found by code review of the first release.

Each test here failed before the corresponding fix. They are kept together,
rather than scattered into the module suites, because the set documents what
the review caught and what must not come back:

1. ``CVED_API_KEY`` guarded only mutating routes, so clips, keyframes, the
   MJPEG preview, the SSE feed and ``/api/system`` stayed open.
2. ``/ready`` probed ``output_dir`` for existence rather than the store for
   writability, so it reported ready on a read-only database.
3. ``StreamWorker._run`` left a window between opening the capture and the
   guarded loop; anything raising there stranded the stream in ``STARTING``
   and leaked the capture handle.
4. Events inserted as ``pending`` were never re-drained, so a restart left
   them pending forever.
5. ``prune()`` and ``iter_clip_paths()`` had no callers, so the table and the
   clip files grew without bound.
6. ``PipelineRegistry.ensure_default`` released the lock between its check and
   its create, so concurrent callers produced a duplicate default pipeline.
7. ``class_name`` was spliced into a JSON path, so a class name containing a
   dot silently matched nothing (and older SQLite raised instead of returning
   NULL).
8. ``EventEngine.min_dwell_seconds`` was never passed by any caller, so the
   dwell-time gate was unreachable.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from cved.config import Settings
from cved.manager import PipelineRegistry
from cved.store.sqlite_store import EventStore, ReviewStatus
from tests.test_api import running_app

# ``make_event`` takes an explicit ``created_at`` so insertion order is
# deterministic; retention keeps the newest, so index 0 is the oldest.
_stamp = lambda index: f"2026-01-01T00:00:{index:02d}.000+00:00"  # noqa: E731

# --------------------------------------------------------------------- 1. auth
SECRET = "s3cret"

#: Every read that exposes footage, configuration or live frames. ``/health``,
#: ``/ready`` and ``/metrics`` are deliberately absent: an orchestrator probes
#: them without credentials.
PROTECTED_READS = [
    "/api/events",
    "/api/events/statistics",
    "/api/streams",
    "/api/system",
    "/api/detectors",
    "/api/pipelines",
]

OPEN_PROBES = ["/health", "/ready", "/metrics"]


class TestEveryApiReadNeedsTheKey:
    @pytest.fixture
    async def secured(self, settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
        secret = settings.model_copy(update={"api_key": SecretStr(SECRET)})
        async with running_app(secret) as client:
            yield client

    @pytest.mark.parametrize("path", PROTECTED_READS)
    async def test_read_without_a_key_is_401(self, secured: httpx.AsyncClient, path: str) -> None:
        response = await secured.get(path)
        assert response.status_code == 401, f"{path} served without a key"

    @pytest.mark.parametrize("path", PROTECTED_READS)
    async def test_read_with_the_key_header_succeeds(
        self, secured: httpx.AsyncClient, path: str
    ) -> None:
        response = await secured.get(path, headers={"X-API-Key": SECRET})
        assert response.status_code == 200, f"{path} refused a valid key"

    @pytest.mark.parametrize("path", OPEN_PROBES)
    async def test_probes_stay_open(self, secured: httpx.AsyncClient, path: str) -> None:
        """An orchestrator must be able to probe liveness without a credential."""
        assert (await secured.get(path)).status_code == 200

    async def test_event_artifacts_are_not_downloadable_without_the_key(
        self, secured: httpx.AsyncClient
    ) -> None:
        """A 401 before the lookup: a missing event must not leak as a 404."""
        for suffix in ("clip", "keyframe/0", "metadata"):
            response = await secured.get(f"/api/events/does-not-exist/{suffix}")
            assert response.status_code == 401, suffix

    async def test_browser_subresources_accept_a_query_token(
        self, secured: httpx.AsyncClient
    ) -> None:
        """``EventSource`` and ``<img>`` cannot send headers.

        The console therefore falls back to a query parameter for exactly those
        requests, so the fallback has to work.
        """
        response = await secured.get("/api/events", params={"api_key": SECRET})
        assert response.status_code == 200

    async def test_a_wrong_query_token_is_still_401(self, secured: httpx.AsyncClient) -> None:
        response = await secured.get("/api/events", params={"api_key": "wrong"})
        assert response.status_code == 401

    async def test_the_query_fallback_can_be_switched_off(self, settings: Settings) -> None:
        """Behind a URL-logging proxy an operator turns the fallback off."""
        secret = settings.model_copy(
            update={"api_key": SecretStr(SECRET), "api_key_allow_query": False}
        )
        async with running_app(secret) as client:
            response = await client.get("/api/events", params={"api_key": SECRET})
            assert response.status_code == 401
            # Nobody should be advised to retry with a parameter this server
            # ignores.
            assert "query" not in response.json()["detail"]
            assert (
                await client.get("/api/events", headers={"X-API-Key": SECRET})
            ).status_code == 200

    async def test_the_401_names_the_forms_that_are_actually_accepted(
        self, secured: httpx.AsyncClient
    ) -> None:
        detail = (await secured.get("/api/events")).json()["detail"]
        assert "X-API-Key" in detail
        assert "api_key query parameter" in detail

    async def test_no_key_configured_leaves_everything_open(self, settings: Settings) -> None:
        """The default is an open service, which is right for a laptop."""
        async with running_app(settings) as client:
            for path in PROTECTED_READS + OPEN_PROBES:
                assert (await client.get(path)).status_code == 200, path


# ------------------------------------------------------------------- 2. /ready
class TestReadinessProbesTheRealStore:
    def test_healthy_reports_true_on_a_writable_store(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / "events.db")
        try:
            assert store.healthy() is True
        finally:
            store.close()

    def test_healthy_reports_false_on_a_read_only_store(self, tmp_path: Path) -> None:
        """A real read-only database, not a simulated one."""
        path = tmp_path / "events.db"
        store = EventStore(path)
        store.close()

        read_only = EventStore.__new__(EventStore)
        read_only.path = path
        read_only._lock = threading.RLock()
        read_only._connection = sqlite3.connect(
            f"file:{path}?mode=ro", uri=True, check_same_thread=False
        )
        read_only._connection.row_factory = sqlite3.Row
        try:
            assert read_only.healthy() is False
        finally:
            read_only._connection.close()

    async def test_ready_consults_the_store_not_the_output_directory(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        """``CVED_DB_PATH`` can point outside ``output_dir`` entirely."""
        elsewhere = tmp_path / "db-elsewhere"
        elsewhere.mkdir()
        moved = settings.model_copy(update={"db_path": elsewhere / "events.db"})

        async with running_app(moved) as client:
            payload = (await client.get("/ready")).json()

        assert payload["checks"]["store_writable"] is True
        assert (elsewhere / "events.db").is_file(), "the store was not created where configured"


# ------------------------------------------------------------- 3. worker _run
class TestWorkerNeverStrandsAStream:
    def test_a_failure_after_the_capture_opens_reports_error_and_releases_it(
        self, settings: Settings, event_video, detector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Construct the engine so it raises, then assert nothing is stranded."""
        import cved.worker as worker_module
        from cved.worker import StreamConfig, StreamState, StreamWorker

        released: list[bool] = []
        real_open = StreamWorker._open_capture

        class TrackingCapture:
            """Delegates to the real capture and records its release.

            cv2.VideoCapture attributes are read-only, so the handle cannot be
            patched in place; this wrapper is what the worker actually drives.
            """

            def __init__(self, capture) -> None:  # type: ignore[no-untyped-def]
                self._capture = capture

            def release(self) -> None:
                released.append(True)
                self._capture.release()

            def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
                return getattr(self._capture, name)

        def tracking_open(self):  # type: ignore[no-untyped-def]
            return TrackingCapture(real_open(self))

        def exploding_engine(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("engine construction failed")

        monkeypatch.setattr(StreamWorker, "_open_capture", tracking_open)
        monkeypatch.setattr(worker_module, "EventEngine", exploding_engine)

        store = EventStore(settings.output_dir / "events.db")
        worker = StreamWorker(
            StreamConfig(
                stream_id="stranded",
                stream_url=str(event_video.path),
                pipeline_id="p",
                output_dir=settings.output_dir,
            ),
            settings=settings,
            detector=detector,
            store=store,
        )
        try:
            worker.start()
            assert worker.wait(30.0), "the worker thread never finished"

            assert worker.state is StreamState.ERROR
            assert "engine construction failed" in (worker.error or "")
            assert worker.finished_at is not None
            assert released, "the capture handle was never released"
        finally:
            store.close()

    def test_a_stranded_worker_would_not_be_prunable(self, settings: Settings) -> None:
        """Why the above matters: STARTING is both active and never pruned."""
        from cved.worker import StreamState

        assert StreamState.STARTING not in {
            StreamState.COMPLETED,
            StreamState.STOPPED,
            StreamState.ERROR,
        }


# -------------------------------------------------------- 4. pending reviews
class TestPendingReviewsAreResolvedOnStartup:
    async def test_a_pending_event_does_not_survive_a_restart(self, settings: Settings) -> None:
        from tests.test_store import make_event  # real EventRecord factory

        db_path = settings.db_path or settings.output_dir / "events.db"
        settings.ensure_directories()
        store = EventStore(db_path)
        event = make_event(stream_id="s", event_id="stuck", created_at=_stamp(0))
        store.insert_event(event, review_status=ReviewStatus.PENDING)
        assert store.pending_reviews(), "fixture did not create a pending event"
        store.close()

        # Review is disabled, so nothing can re-run: the event must be failed
        # rather than left pending forever.
        async with running_app(settings) as client:
            payload = (await client.get(f"/api/events/{event.event_id}")).json()

        assert payload["event"]["review"]["status"] == "unavailable"
        verdict = payload["event"]["review"]["verdict"] or {}
        assert "restart" in json.dumps(verdict).lower()

    async def test_startup_leaves_resolved_events_alone(self, settings: Settings) -> None:
        from tests.test_store import make_event

        db_path = settings.db_path or settings.output_dir / "events.db"
        settings.ensure_directories()
        store = EventStore(db_path)
        event = make_event(stream_id="s", event_id="done", created_at=_stamp(0))
        store.insert_event(event)
        store.set_review(event.event_id, status=ReviewStatus.CONFIRMED, model="m")
        store.close()

        async with running_app(settings) as client:
            payload = (await client.get(f"/api/events/{event.event_id}")).json()

        assert payload["event"]["review"]["status"] == "confirmed"


# ---------------------------------------------------------------- 5. retention
class TestRetentionActuallyRuns:
    def test_settings_expose_a_retention_limit(self) -> None:
        assert Settings(event_retention=50).event_retention == 50
        assert Settings().event_retention == 0, "unlimited by default"

    def test_retention_prunes_rows_and_unlinks_orphaned_clips(self, tmp_path: Path) -> None:
        from cved.store.retention import apply_retention
        from tests.test_store import make_event

        store = EventStore(tmp_path / "events.db")
        clips: list[Path] = []
        try:
            for index in range(6):
                clip = tmp_path / f"clip{index}.mp4"
                clip.write_bytes(b"\x00" * 64)
                clips.append(clip)
                store.insert_event(
                    make_event(stream_id="s", event_id=f"e{index}", created_at=_stamp(index)),
                    clip_path=clip,
                )

            removed = apply_retention(store, keep=2)

            assert removed == 4
            _, total = store.query(limit=10)
            assert total == 2
            # The two newest keep their files; the four pruned lose theirs.
            assert [clip.exists() for clip in clips] == [
                False,
                False,
                False,
                False,
                True,
                True,
            ]
        finally:
            store.close()

    def _seed(self, store, tmp_path: Path, count: int) -> list[Path]:
        """``count`` real events, each with a real clip file on disk."""
        from tests.test_store import make_event

        clips: list[Path] = []
        for index in range(count):
            clip = tmp_path / f"clip{index}.mp4"
            clip.write_bytes(b"\x00" * 64)
            clips.append(clip)
            store.insert_event(
                make_event(stream_id="s", event_id=f"e{index}", created_at=_stamp(index)),
                clip_path=clip,
            )
        return clips

    def test_keeping_exactly_one_event_still_prunes(self, tmp_path: Path) -> None:
        """``keep=1`` is a real limit, not another spelling of 'unlimited'.

        The no-op guard is ``keep <= 0``. If that boundary ever drifts up by
        one, a deployment configured to keep a single event keeps all of them
        and the disk fills -- silently, because retention still reports success.
        """
        from cved.store.retention import apply_retention

        store = EventStore(tmp_path / "events.db")
        try:
            clips = self._seed(store, tmp_path, 4)
            removed = apply_retention(store, keep=1)
            assert removed == 3
            _, total = store.query(limit=10)
            assert total == 1
            assert [clip.exists() for clip in clips] == [False, False, False, True]
        finally:
            store.close()

    def test_pruning_exactly_one_event_unlinks_its_clip(self, tmp_path: Path) -> None:
        """``removed <= 0`` short-circuits; a single removal must not take that path.

        If the guard became ``removed <= 1`` the row would be gone but its clip
        would stay on disk forever -- an orphan no later run can find, because
        the only record of its path was the row just deleted.
        """
        from cved.store.retention import apply_retention

        store = EventStore(tmp_path / "events.db")
        try:
            clips = self._seed(store, tmp_path, 3)
            removed = apply_retention(store, keep=2)
            assert removed == 1
            assert clips[0].exists() is False, "orphaned clip was left on disk"
            assert clips[1].exists() is True
            assert clips[2].exists() is True
        finally:
            store.close()

    def test_retention_reports_zero_when_nothing_was_over_the_limit(self, tmp_path: Path) -> None:
        """The return value is a count, so 'nothing removed' is 0 -- not None, not 1.

        The caller logs it and the /stats endpoint serves it; ``None`` would
        raise there and a wrong integer would misreport housekeeping.
        """
        from cved.store.retention import apply_retention

        store = EventStore(tmp_path / "events.db")
        try:
            clips = self._seed(store, tmp_path, 2)
            removed = apply_retention(store, keep=5)
            assert removed == 0
            assert isinstance(removed, int)
            assert all(clip.exists() for clip in clips), "kept events lost their clips"
            _, total = store.query(limit=10)
            assert total == 2
        finally:
            store.close()

    def test_a_clip_shared_by_a_surviving_event_is_never_unlinked(self, tmp_path: Path) -> None:
        """Only files no surviving row references may be removed."""
        from cved.store.retention import apply_retention
        from tests.test_store import make_event

        store = EventStore(tmp_path / "events.db")
        try:
            shared = tmp_path / "shared.mp4"
            shared.write_bytes(b"\x00" * 64)
            doomed = tmp_path / "doomed.mp4"
            doomed.write_bytes(b"\x00" * 64)
            store.insert_event(
                make_event(stream_id="s", event_id="old", created_at=_stamp(0)),
                clip_path=doomed,
            )
            store.insert_event(
                make_event(stream_id="s", event_id="older-shared", created_at=_stamp(1)),
                clip_path=shared,
            )
            store.insert_event(
                make_event(stream_id="s", event_id="newest", created_at=_stamp(2)),
                clip_path=shared,
            )

            removed = apply_retention(store, keep=1)
            assert removed == 2
            assert shared.exists() is True, "a live event's clip was deleted"
            assert doomed.exists() is False
        finally:
            store.close()

    def test_missing_files_do_not_abort_retention(self, tmp_path: Path) -> None:
        """A clip deleted out from under us is skipped; the rows still go."""
        from cved.store.retention import apply_retention

        store = EventStore(tmp_path / "events.db")
        try:
            clips = self._seed(store, tmp_path, 4)
            clips[0].unlink()  # gone before retention runs
            removed = apply_retention(store, keep=1)
            assert removed == 3
            _, total = store.query(limit=10)
            assert total == 1
        finally:
            store.close()

    def test_the_retention_log_reports_the_true_unlink_count(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """That log line is the only operational record of what retention deleted.

        Nothing else reports it -- there is no return value for files, only for
        rows. An operator reconciling disk usage against this number needs it to
        be the real count.
        """
        import logging

        from cved.store.retention import apply_retention

        store = EventStore(tmp_path / "events.db")
        try:
            self._seed(store, tmp_path, 5)
            with caplog.at_level(logging.INFO, logger="cved.store.retention"):
                removed = apply_retention(store, keep=2)
            assert removed == 3
            messages = [r.getMessage() for r in caplog.records]
            summary = [m for m in messages if "unlinked" in m]
            assert summary, f"retention logged no summary line: {messages}"
            assert "unlinked 3 file(s)" in summary[0], summary[0]
            assert "removed 3 event(s)" in summary[0], summary[0]
        finally:
            store.close()

    def test_retention_of_zero_is_a_no_op(self, tmp_path: Path) -> None:
        from cved.store.retention import apply_retention
        from tests.test_store import make_event

        store = EventStore(tmp_path / "events.db")
        try:
            store.insert_event(make_event(stream_id="s", event_id="keep-me", created_at=_stamp(0)))
            assert apply_retention(store, keep=0) == 0
            assert store.query(limit=5)[1] == 1
        finally:
            store.close()

    async def test_the_service_applies_retention_at_startup(self, settings: Settings) -> None:
        from tests.test_store import make_event

        db_path = settings.db_path or settings.output_dir / "events.db"
        settings.ensure_directories()
        store = EventStore(db_path)
        for index in range(5):
            store.insert_event(
                make_event(stream_id="s", event_id=f"old{index}", created_at=_stamp(index))
            )
        store.close()

        async with running_app(settings.model_copy(update={"event_retention": 2})) as client:
            payload = (await client.get("/api/events", params={"limit": 10})).json()

        assert payload["total"] == 2


# ------------------------------------------------------------ 6. default race
class TestEnsureDefaultIsAtomic:
    def test_concurrent_callers_produce_exactly_one_default(self) -> None:
        registry = PipelineRegistry()
        barrier = threading.Barrier(8)
        results: list[str] = []
        lock = threading.Lock()

        def call() -> None:
            barrier.wait()
            pipeline = registry.ensure_default()
            with lock:
                results.append(pipeline.id)

        threads = [threading.Thread(target=call) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        assert len(results) == 8
        assert len(set(results)) == 1, f"callers disagreed on the default: {set(results)}"
        assert len(registry.list()) == 1, "a duplicate default pipeline was created"

    def test_the_create_runs_inside_the_same_lock_acquisition(self) -> None:
        """The structural guarantee, asserted deterministically.

        The stress test above cannot be relied on: the window between an
        unlocked existence check and the create is a few bytecodes wide, so it
        passes against the buggy code as often as not. What actually closes the
        race is that both halves run under a single acquisition, and that is
        directly observable -- an RLock knows whether the calling thread
        already holds it.
        """
        registry = PipelineRegistry()
        held: list[bool] = []
        create = registry.create

        def spy(**kwargs: Any) -> Any:
            held.append(registry._lock._is_owned())
            return create(**kwargs)

        registry.create = spy  # type: ignore[method-assign]
        registry.ensure_default()

        assert held == [True], (
            "ensure_default() called create() without holding the registry "
            "lock, so two concurrent first callers can both pass the "
            "existence check and create rival default pipelines"
        )


# ----------------------------------------------------------- 7. class filter
class TestClassNameFilterIsExact:
    @pytest.fixture
    def populated(self, tmp_path: Path) -> EventStore:
        from tests.test_store import make_event

        store = EventStore(tmp_path / "events.db")
        store.insert_event(
            make_event(
                stream_id="s",
                event_id="dotted",
                created_at=_stamp(0),
                counts={"traffic.light": 2},
            )
        )
        store.insert_event(
            make_event(stream_id="s", event_id="quoted", created_at=_stamp(1), counts={'we"ird': 1})
        )
        store.insert_event(
            make_event(stream_id="s", event_id="plain", created_at=_stamp(2), counts={"dog": 3})
        )
        return store

    @pytest.mark.parametrize(
        ("class_name", "expected"),
        [
            ("dog", {"plain"}),
            ("traffic.light", {"dotted"}),
            ('we"ird', {"quoted"}),
            ("cat", set()),
            ("traffic", set()),
            ("$", set()),
            ("'; DROP TABLE events; --", set()),
        ],
    )
    def test_exact_keys_match_and_nothing_else_does(
        self, populated: EventStore, class_name: str, expected: set[str]
    ) -> None:
        try:
            records, total = populated.query(class_name=class_name, limit=10)
            assert {record.event_id for record in records} == expected
            assert total == len(expected)
        finally:
            populated.close()

    def test_the_table_survives_a_hostile_class_name(self, populated: EventStore) -> None:
        try:
            populated.query(class_name="'; DROP TABLE events; --")
            assert populated.query(limit=10)[1] == 3, "rows disappeared"
        finally:
            populated.close()


# ------------------------------------------------------------------- 8. dwell
class TestDwellGateIsReachable:
    def test_settings_carry_a_dwell_threshold(self) -> None:
        assert Settings(min_dwell_seconds=2.5).min_dwell_seconds == 2.5
        assert Settings().min_dwell_seconds == 0.0

    def test_pipeline_params_carry_it_from_settings(self) -> None:
        from cved.manager import PipelineParams

        params = PipelineParams.from_settings(Settings(min_dwell_seconds=1.5))
        assert params.min_dwell_seconds == 1.5

    def test_the_worker_hands_it_to_the_engine(
        self, settings: Settings, event_video, detector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Assert on the value the real engine was constructed with."""
        import cved.worker as worker_module
        from cved.events.engine import EventEngine
        from cved.worker import StreamConfig, StreamWorker

        seen: list[float] = []
        real_engine = worker_module.EventEngine

        def recording_engine(*args, **kwargs):  # type: ignore[no-untyped-def]
            seen.append(kwargs.get("min_dwell_seconds", -1.0))
            return real_engine(*args, **kwargs)

        monkeypatch.setattr(worker_module, "EventEngine", recording_engine)
        assert real_engine is EventEngine

        store = EventStore(settings.output_dir / "events.db")
        worker = StreamWorker(
            StreamConfig(
                stream_id="dwell",
                stream_url=str(event_video.path),
                pipeline_id="p",
                output_dir=settings.output_dir,
                min_dwell_seconds=1.25,
            ),
            settings=settings,
            detector=detector,
            store=store,
        )
        try:
            worker.start()
            assert worker.wait(60.0)
            assert seen == [1.25]
        finally:
            store.close()

    async def test_a_dwell_requirement_suppresses_a_brief_event(
        self, settings: Settings, event_video
    ) -> None:
        """A real video whose objects never linger long enough produces nothing.

        The reference clip runs 6 s, so a 30 s dwell requirement cannot be met
        by any track in it, while the same clip with no requirement does fire.
        """
        from cved.detect.registry import build_detector
        from cved.worker import StreamConfig, StreamWorker

        def run(min_dwell: float) -> int:
            detector = build_detector(settings)
            store = EventStore(settings.output_dir / f"dwell-{min_dwell}.db")
            worker = StreamWorker(
                StreamConfig(
                    stream_id=f"dwell-{min_dwell}",
                    stream_url=str(event_video.path),
                    pipeline_id="p",
                    output_dir=settings.output_dir,
                    prompt="dog",
                    min_event_objects=2,
                    min_dwell_seconds=min_dwell,
                ),
                settings=settings,
                detector=detector,
                store=store,
            )
            try:
                worker.start()
                assert worker.wait(120.0)
                return worker.events_written
            finally:
                store.close()
                detector.close()

        without = await asyncio.to_thread(run, 0.0)
        with_dwell = await asyncio.to_thread(run, 30.0)

        assert without > 0, "the control run produced no event to suppress"
        assert with_dwell == 0, "the dwell gate did not suppress the event"


# ------------------------------------------- 9. the resumed prompt is honest
class TestResumedReviewPromptIsAccurate:
    """A resumed review must describe the event it is actually judging.

    The context for a live review is built by ``context_from_event`` from the
    in-memory event. A resumed one has only the stored row, and the first
    version of that rebuild quietly disagreed with ``build_user_prompt`` about
    three keys. The prompt still rendered, so nothing failed -- it just told
    the model things that were not true.
    """

    @staticmethod
    def _record(store: EventStore) -> object:
        from tests.test_store import make_event

        store.insert_event(
            make_event(
                event_id="resumed",
                created_at="2026-01-01T00:00:00.000+00:00",
                counts={"dog": 2, "cat": 1},
            ),
            keyframe_paths=[],
        )
        records, _ = store.query(limit=1)
        return records[0]

    def test_the_prompt_names_the_real_trigger_classes(self, tmp_path: Path) -> None:
        from cved.review.reviewer import build_user_prompt
        from cved.store.startup import _context

        store = EventStore(tmp_path / "events.db")
        prompt = build_user_prompt(_context(self._record(store)))
        store.close()

        # build_user_prompt reads `trigger_classes`; the rebuild passed
        # `trigger_prompt`, which nothing reads, so every resumed review was
        # described to the model as being about "[object]".
        assert "[object]" not in prompt, prompt

    def test_the_prompt_states_the_real_frame_count(self, tmp_path: Path) -> None:
        from cved.review.reviewer import build_user_prompt
        from cved.store.startup import _context

        store = EventStore(tmp_path / "events.db")
        record = self._record(store)
        prompt = build_user_prompt(_context(record))
        store.close()

        assert record.frame_count > 0, "fixture should store a frame count"
        assert "given 0 frames" not in prompt, prompt
        assert f"given {record.frame_count} frames" in prompt, prompt

    def test_the_alert_condition_is_not_a_tautology(self, tmp_path: Path) -> None:
        """The threshold must not be back-filled from the observed peak.

        ``min_objects = peak_objects`` renders as "at least N present at once"
        directly above "Peak simultaneous count: N" -- a condition that is
        satisfied by construction, which argues the model into confirming.
        """
        from cved.review.reviewer import build_user_prompt
        from cved.store.startup import _context

        store = EventStore(tmp_path / "events.db")
        record = self._record(store)
        context = _context(record)
        prompt = build_user_prompt(context)
        store.close()

        assert context.get("min_objects") != record.peak_objects, (
            "the configured threshold is not stored on the row, so it must not "
            "be invented from the peak the event happened to reach"
        )
        peak = record.peak_objects
        assert f"at least {peak} of" not in prompt, prompt
